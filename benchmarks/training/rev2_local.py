"""Run one size and training horizon from a Rev 2 job matrix on the Mac.

Without --execute, verify the plan and local files only. Rerun the same
command to resume from the last committed shard. Only complete, verified
fits are published under OUT/models. No matches are scheduled.
"""

import argparse
import math
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.data import rev2_labels as labels
from benchmarks.data.rev2_cache import BLOCK, PROTECTED, check
from benchmarks.data.rev2_sprint import MANIFEST
from benchmarks.evaluation.rev2_matches import L1, digest, read, save
from benchmarks.evaluation.rev2_teacher_audit import validate
from benchmarks.reporting.rev2_comparison import check_match, load
from benchmarks.training import rev2, rev2_fleet
from benchmarks.training.rev2_confirm import trainer_lock
from benchmarks.training.rev2_regret import WEIGHT
from benchmarks.training.rev2_tournament import expected_params, verify_snapshots
from benchmarks.training.rev2_worker import artifacts


def prepare(work, path, label_manifest, guard):
    jobs = rev2_fleet.matrix(path, "metal", "ordinary")
    if len({(j["size"], j["positions"]) for j in jobs.values()}) != 1:
        raise ValueError("Use one size and one training horizon per Mac run")
    external = [j for j in jobs.values() if j["teacher"] == "bt4"]
    if bool(external) != (label_manifest is not None):
        raise ValueError("Supply --label-manifest exactly when using BT4")
    positions = next(iter(jobs.values()))["positions"]
    manifest = check(work / "v61/data/manifest20.json", MANIFEST)
    shards, dev = rev2.select(manifest, positions)
    check(work / "v59/panel/dev.npz", dev)
    original = read(manifest)["shards"]
    if external:
        validate(work / "v63")
        identity, keys = labels.bind(label_manifest, shards)
        for job in external:
            job.update(identity)
    for i, item in enumerate(shards):
        guard()
        audit = dict(source=item["sha256"], protected=list(PROTECTED.values()), checker=1)
        if (item["file"] != f"shard{i:02d}.npz" or original[i]["teacher"] != L1
                or item["rows"] != BLOCK or read(manifest.parent / f"audit{i:02d}.json") != audit):
            raise ValueError(f"Wrong V61 shard or audit {i}")
        source = check(manifest.parent / item["file"], item["sha256"])
        if external:
            with np.load(source, allow_pickle=False) as data:
                legal = np.arange(80) < data["count"][:, None]
            labels.unpack(keys[i], legal)
    for job in jobs.values():
        job["stage"] = "local"
    return dict(jobs=jobs, execution_order=list(jobs), device="metal", mlx=mx.__version__, batch=512, warmup=256,
                manifest_sha256=MANIFEST, dev_sha256=dev, shards=shards, l1_sha256=L1,
                trainer_sha256=digest(Path(rev2.__file__)))


def train(work, folder, request, job, label_manifest, guard):
    options = {k: job[k] for k in ("size", "variant", "seed", "positions", "blend",
                                   "method", "snapshots", "auxiliary")}
    if job["teacher"] == "bt4":
        options.update(label_manifest=label_manifest, labels_sha256=job["labels_sha256"])
    rev2.fit(check(work / "v61/data/manifest20.json", request["manifest_sha256"]),
             work / "v59/panel/dev.npz", folder, batch=request["batch"], warmup=request["warmup"],
             check=guard, **options)


def verify(folder, request, job, references):
    row, _, _ = load(folder)
    params = expected_params(job["size"], job["variant"])
    auxiliary = job["auxiliary"] != "none"
    expected = {k: job[k] for k in ("size", "variant", "seed", "positions", "blend")}
    expected.update({k: request[k] for k in ("mlx", "shards", "dev_sha256", "batch", "warmup")})
    expected.update(inference="rev2", passes=2, params=params, optimizer="muon", precision="bf16",
                    labels_sha256=job.get("labels_sha256"), teacher_export=job.get("teacher_export"),
                    training_params=params + 33 if auxiliary else None,
                    auxiliary_weight=WEIGHT if auxiliary else None)
    if (any(row.get(k) != v for k, v in expected.items())
            or row.get("order_seed", job["seed"]) != job["seed"]
            or row.get("teacher_adjustment", "raw") != job["method"]
            or row.get("auxiliary", "none") != job["auxiliary"]
            or "batching" in row or "schedule_positions" in row
            or (folder / "receipt.json").exists() or (folder / "cost.json").exists()):
        raise ValueError("Local fit differs from the requested recipe")
    check_match(row, references.get(job["seed"], row))
    if row["curve"][-1]["dev"] != row["dev"]:
        raise ValueError("Final evaluation differs from the training curve")
    if job["method"] == "fade":
        for i, point in enumerate(row["curve"]):
            share = rev2.teacher_share(job["blend"], "fade", i * BLOCK, BLOCK, job["positions"])
            if not math.isclose(point["teacher_share"], share):
                raise ValueError("Wrong teacher schedule")
    _, snapshots = artifacts(folder, job["snapshots"])
    verify_snapshots(snapshots, job["snapshots"], row)
    for path in [folder, *(folder / f"at-{n}" for n in job["snapshots"])]:
        rev2.load_model(path / "model.safetensors")
    references.setdefault(job["seed"], row)
    return digest(folder / "model.json")


def metal():
    if not mx.metal.is_available():
        raise RuntimeError("The Mac trainer requires Metal")
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(550 * 2**20)


def run(work, out, request, label_manifest, guard):
    with trainer_lock(work):
        guard()
        metal()
        models, pending = out / "models", out / ".pending"
        for directory in (models, pending):
            if directory.is_symlink():
                raise ValueError("Refusing linked model storage")
            directory.mkdir(parents=True, exist_ok=True)
        save(out / "request.json", request)
        stamp = digest(out / "request.json")
        references, completed = {}, {}
        for name, job in request["jobs"].items():
            guard()
            dest, progress = models / name, pending / name
            if dest.is_symlink() or progress.is_symlink() or (dest.exists() and progress.exists()):
                raise ValueError("Ambiguous local fit directory")
            if dest.exists():
                folder = dest
            else:
                if (out / "result.json").exists():
                    raise ValueError("Missing previously published model")
                folder = progress
                print("Fitting", name, flush=True)
                train(work, folder, request, job, label_manifest, guard)
            stamp_model = verify(folder, request, job, references)
            seal = dict(request=stamp, name=name, model=stamp_model)
            if folder == dest:
                if read(folder / "local.json") != seal:
                    raise ValueError("Changed local fit receipt")
            else:
                save(folder / "local.json", seal)
                folder.rename(dest)
            completed[name] = stamp_model
            print(name, "verified", stamp_model, flush=True)
            mx.clear_cache()
        save(out / "result.json", dict(request=stamp, models=completed))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "jobs", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--label-manifest", type=Path)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args(argv)
    work, out = args.work.resolve(), args.out.resolve()
    if not out.is_relative_to(work / "v63") or out == work / "v63":
        p.error("Keep each local run under WORK/v63")
    stops = [work / f"v{version}/control/STOP" for version in (27, 61, 62, 63)]
    stops.extend([work / "v61/STOP", out / "STOP"])

    def guard():
        if any(path.exists() for path in stops):
            raise InterruptedError("Local fit stop requested")

    guard()
    request = prepare(work, args.jobs, args.label_manifest, guard)
    if (out / "request.json").exists() and read(out / "request.json") != request:
        raise ValueError("Different existing local run")
    print(len(request["jobs"]), "Mac fits", request["dev_sha256"], flush=True)
    if args.execute:
        run(work, out, request, args.label_manifest, guard)
    else:
        print("Offline only. No training.")


if __name__ == "__main__":
    main()
