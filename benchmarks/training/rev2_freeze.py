"""Freeze a single development nominee for the two-size 10M confirmation.

Read one job from a development matrix, discard its seed, width and horizon,
and pin the evidence, inputs and backend for each width. Only --write creates
a contract or job matrices. This command never starts training or games.
"""
import argparse
from pathlib import Path

from benchmarks.data.rev2_openings import SIZES
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import rev2_gate as gate
from benchmarks.reporting.rev2_sprint import GPUS
from benchmarks.training import rev2_fleet as fleet
from benchmarks.training.rev2_confirm import order
from benchmarks.training.rev2_regret import WEIGHT


def nominee(jobs, name, labels, shards):
    # Reuse the development matrix validator. Device and batching come from the new pilot.
    plan = fleet.matrix(jobs, next(iter(GPUS)), "ordinary")
    taken = {s for seeds in gate.SEEDS.values() for s in seeds}
    if name not in plan or any(job["seed"] in taken for job in plan.values()):
        raise ValueError("Missing nominee or confirmation seed used in development")
    row = plan[name]
    if (row["auxiliary"] not in ("none", "regret")
            or (row["teacher"] == "bt4") != bool(labels)):
        raise ValueError("Use a qualifying objective and supply --label-manifest only for BT4")
    recipe = {k: row[k] for k in ("variant", "blend", "method", "auxiliary")}
    if row["auxiliary"] == "regret":
        recipe["auxiliary_weight"] = WEIGHT
    if labels:
        recipe.update(label_manifest=str(labels.resolve()), labels_sha256=digest(labels))
    return recipe, gate.teacher_identity(recipe, shards)


def freeze(work, jobs, name, selection, decision, gpus, pilot=None, labels=None):
    root = work / "v61"
    if any((root / k).exists() for k in ("runs/confirm", "matches/confirm", "guards/confirm",
                                        "matches/transfer", "matches/suites")):
        raise ValueError("Confirmation already started")
    if len(decision.strip()) <= 30 or any(gpus.values()) != bool(pilot):
        raise ValueError("Record the selection reason and supply a GPU pilot exactly for fleet fits")
    source = root / "data/manifest20.json"
    if digest(source) != gate.MANIFEST:
        raise ValueError("Wrong archive")
    data = read(source)
    shards = [{k: s[k] for k in ("file", "rows", "sha256")} for s in data["shards"]]
    recipe, teacher = nominee(jobs, name, labels, shards)
    # Read hash declarations only. The evaluator verifies each book at time of use.
    splits = read(root / "openings/manifest.json")["splits"]
    openings = {k: splits[k]["sha256"] for k in (*gate.SEEDS, "transfer", "reserve")}
    if len(set(openings.values())) != len(openings) or any(splits[k]["count"] != SIZES[k] for k in openings):
        raise ValueError("Missing or repeated confirmation books")
    if (digest(root / "suites/manifest.json") != gate.SUITES
            or read(root / "summaries/suite-check.json")["manifest"] != gate.SUITES):
        raise ValueError("Different supplemental suites")
    releases, backends = {}, {}
    for size, gpu in gpus.items():
        path = work.parent / "releases/v1.0.0" / (size + ".safetensors")
        releases[size] = digest(path)
        if read(path.with_suffix(".json"))["weights_sha256"] != releases[size]:
            raise ValueError("Wrong release reference")
        backend = dict(gpu=gpu, mode="ordinary", **gate.panel(work, data, shards, bool(gpu)))
        if gpu:
            mode, export = fleet.calibrated(pilot, gate.WORKER, gpu)
            if teacher and teacher["teacher_export"] != export:
                raise ValueError("Different calibrated BT4 export")
            backend.update(mode=mode, pilot=digest(pilot / "result.json"), source=gate.WORKER)
        backends[size] = backend
    spec = dict(candidate=recipe, development_arm=name, decision=decision,
                selection_sha256=digest(selection), jobs_sha256=digest(jobs),
                seeds=gate.SEEDS, schedule=gate.SCHEDULE, limits=gate.LIMITS, snapshots=gate.SNAPSHOTS,
                backends=backends, manifest_sha256=gate.MANIFEST, suites_sha256=gate.SUITES,
                teacher_sha256=teacher.get("teacher_export", gate.L1 if recipe["blend"] else None),
                openings=openings, releases=releases)
    for size in gate.SEEDS:
        gate.inputs(root, spec, size, verify_book=False)
    return spec


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "jobs", "selection", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--nominee", required=True, help="Exact job name in the development matrix")
    p.add_argument("--decision", required=True)
    for size in gate.SEEDS:
        p.add_argument("--" + size + "-gpu", choices=tuple(GPUS), help="Defaults to Mac")
    p.add_argument("--pilot", type=Path)
    p.add_argument("--label-manifest", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args(argv)
    gpus = {s: getattr(args, s + "_gpu") for s in gate.SEEDS}
    spec = freeze(args.work.resolve(), args.jobs, args.nominee, args.selection, args.decision,
                  gpus, args.pilot, args.label_manifest)
    print(spec["candidate"], spec["backends"], spec["seeds"])
    if not args.write:
        print("Preview only. No decision recorded.")
        return
    args.out.mkdir(parents=True, exist_ok=False)
    for size, gpu in gpus.items():
        if gpu:
            jobs = {f"{size}-{arm}-{s}": gate.fleet_job(size, s, recipe)
                    for _, s, arms in order(spec, [size]) for arm, recipe in arms.items()}
            save(args.out / f"jobs-{size}.json", jobs)
    dest = args.out / "contract.json"
    save(dest, spec)
    print("--contract", dest, "--contract-sha256", digest(dest))


if __name__ == "__main__":
    main()
