"""Verify one size of the preregistered Rev 2 confirmation against a locked recipe."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_bundle import DEV_FIELDS
from benchmarks.data.rev2_sprint import MANIFEST, SUITES
from benchmarks.evaluation.rev2_matches import L1, aggregate, digest, read, save
from benchmarks.reporting.rev2_comparison import compare, paired
from benchmarks.reporting.rev2_replay import validate


LIMITS = {"blunder": 471028, "book": 999999}
PANELS = {"puzzles": (8192, .01), "wins": (1024, .02), "draws": (1024, .02)}
SCHEDULE = dict(positions=10_000_000, batch=512, steps=19540, warmup=256,
                optimizer="muon", precision="bf16")
SEEDS = dict(blunder=[6211, 6212, 6213], book=[6221, 6222, 6223])
ARCHIVE = dict(variant="echo", blend=0., method="raw")
SNAPSHOTS = [1_000_000, 5_000_000]
WORKER = "f4112ae02cbfcbc623436f55a27b1b1cfcc1fedba15e27f7bb162efa8cc0b3ad"


def contract_data(path, expected):
    """Pin the same pre-fit decision for dispatch, evaluation and grading."""
    raw = path.read_bytes()
    spec = json.loads(raw)
    if expected is not None or "backends" in spec:
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Supply the original --contract-sha256 from the freeze")
    return spec


def panel(work, data, shards, cuda):
    """Verify the compact CUDA export without rewriting the Mac development identity."""
    original = work / "v59/panel/dev.npz"
    if digest(original) != data["dev"]:
        raise ValueError("Wrong original development panel")
    if not cuda:
        return dict(dev_sha256=data["dev"], manifest_sha256=MANIFEST)
    folder = work / "v62/transfer"
    slim, manifest = folder / "dev.npz", folder / "manifest-20.json"
    stamp = digest(slim)
    if read(manifest) != dict(shards=shards, dev=stamp, source=MANIFEST):
        raise ValueError("Unexpected 10M CUDA transfer manifest")
    with np.load(original, allow_pickle=False) as x, np.load(slim, allow_pickle=False) as y:
        if y.files != list(DEV_FIELDS):
            raise ValueError("Unexpected CUDA development fields")
        for key in DEV_FIELDS:
            a, b = x[key], y[key]
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                raise ValueError(f"Different CUDA development array {key}")
    return dict(dev_sha256=stamp, manifest_sha256=digest(manifest))


def fleet_job(size, seed, recipe):
    """The public rev2_fleet matrix format. Bind runtime fields separately."""
    teacher = "l1" if recipe["blend"] else "archive"
    if recipe.get("label_manifest"):
        teacher = "bt4"
    return dict(size=size, seed=seed, positions=SCHEDULE["positions"], snapshots=SNAPSHOTS,
                variant=recipe["variant"], blend=recipe["blend"], method=recipe["method"],
                auxiliary=recipe.get("auxiliary", "none"), teacher=teacher)


def fleet_receipt(folder, backend, job, meta, complete):
    """A published pair can play immediately. Grading also requires the full fleet result."""
    model = folder.resolve()
    fleet = model.parent.parent
    if model.parent.name != "models" or model.name != folder.name:
        raise ValueError("Expected a named fleet model directory")
    request, cost = read(fleet / "request.json"), read(model / "cost.json")
    seal = {name: digest(model / name) for name in ("model.json", "cost.json")}
    if seal != read(model / "receipt.json"):
        raise ValueError("Changed fleet receipt")
    job.update(stage="fleet", gpu=backend["gpu"], mode=backend["mode"])
    inventory = {"manifest.json": backend["manifest_sha256"], "dev.npz": backend["dev_sha256"]}
    if job["teacher"] == "bt4":
        job.update(labels_sha256=meta["labels_sha256"], teacher_export=meta["teacher_export"])
        inventory["bt4.json"] = job["labels_sha256"]
    if (request["source"] != WORKER or request["pilot"] != backend["pilot"]
            or request["gpu"] != job["gpu"] or request["jobs"].get(model.name) != job
            or any(request["inventory"][k]["sha256"] != v for k, v in inventory.items())
            or cost["job"] != job or cost["mlx"] != meta["mlx"]
            or job["gpu"].split("-")[0].rstrip("!") not in cost["device"]
            or cost["metrics"]["weights"] != meta["weights_sha256"]):
        raise ValueError("Different fleet inputs or backend")
    if complete:
        result = read(fleet / "result.json")
        seal.update(request=digest(fleet / "request.json"), result=digest(fleet / "result.json"))
        if (result["request"] != seal["request"]
                or result["models"].keys() != request["jobs"].keys()
                or result["models"][model.name] != seal["model.json"]):
            raise ValueError("Incomplete or mismatched fleet result")
    return seal


def match_checks(result):
    runs = result["by_run"]
    if (result["cap"] != 320 or len(runs) != 3 or result["opening_families"] != 256 or result["games"] != 1536
            or any(r["games"] != 512 for r in runs)):
        raise ValueError("Expected three pairs of fits on 256 opening pairs")
    return dict(score=result["observed_score_bounds"][0] >= .55,
                lower_bound=result["paired_bootstrap_95pct"][0] > .5,
                seed_majority=sum(r["observed_score_bounds"][0] > .5 for r in runs) >= 2)


def differences(a, b, count, margin):
    """Align by case, keep all seeds together and flag intervals spanning the margin."""
    if len(a) != 3 or len(b) != 3:
        raise ValueError("Expected three results per arm")
    cases = sorted(a[0])
    if len(cases) != count or any(sorted(x) != cases for x in [*a, *b]):
        raise ValueError("Confirmation cases differ")

    def values(arm):
        return [[row[key] for key in cases] for row in arm]

    x, y = values(a), values(b)
    result = paired(x, y)
    return dict(**result, candidate_totals=list(map(sum, x)), reference_totals=list(map(sum, y)),
                margin=margin, within_margin=result["change"] >= -margin,
                lower_clears_margin=result["ci95"][0] >= -margin)


def teacher_identity(recipe, shards):
    if recipe.get("label_manifest") is not None:
        from benchmarks.data.rev2_labels import bind
        if not recipe.get("labels_sha256") or not recipe["blend"]:
            raise ValueError("A locked external teacher requires a pinned manifest")
        teacher, _ = bind(recipe["label_manifest"], shards, recipe["labels_sha256"])
        if [r["rows"] for r in read(Path(recipe["label_manifest"]))["shards"]] != [s["rows"] for s in shards]:
            raise ValueError("Teacher manifest must cover exactly the locked rows")
        return teacher
    if recipe.get("labels_sha256") is not None:
        raise ValueError("Missing external teacher manifest")
    return {}


def locked_teacher(spec, shards):
    recipe = spec["candidate"]
    identity = teacher_identity(recipe, shards)
    if "backends" in spec:
        from benchmarks.training.rev2_regret import WEIGHT
        kind = recipe.get("auxiliary", "none")
        expected = identity.get("teacher_export", L1 if recipe["blend"] else None)
        if (spec["teacher_sha256"] != expected or recipe["method"] not in ("raw", "fade")
                or kind not in ("none", "regret")
                or recipe.get("auxiliary_weight") != (WEIGHT if kind == "regret" else None)):
            raise ValueError("Different teacher or unregistered objective")
    return identity


def check_record(record, recipe, size, seed, shards, dev, *, teacher=None):
    if teacher is None:
        teacher = teacher_identity(recipe, shards)
    if (any(record.get(k) != teacher.get(k) for k in ("labels_sha256", "teacher_export"))
            or record.get("labels_sha256") != recipe.get("labels_sha256")):
        raise ValueError("Wrong teacher for the locked trial")
    auxiliary = recipe.get("auxiliary", "none")
    weight = None
    if auxiliary == "regret":
        from benchmarks.training.rev2_regret import WEIGHT
        weight = WEIGHT
    if (auxiliary not in ("none", "regret") or recipe.get("auxiliary_weight", weight) != weight
            or recipe["method"] == "permute"):
        raise ValueError("Control or unregistered objective cannot qualify")
    expected = dict(**SCHEDULE, size=size, seed=seed, shards=shards, dev_sha256=dev,
                    variant=recipe["variant"], blend=recipe["blend"], inference="rev2")
    for key, value in expected.items():
        if record[key] != value:
            raise ValueError(f"Unexpected {key} for {size} seed {seed}")
    if (record.get("teacher_adjustment", "raw") != recipe["method"]
            or record.get("auxiliary", "none") != auxiliary
            or record.get("auxiliary_weight") != weight
            or "arm" in record
            or record.get("order_seed", seed) != seed
            or record["passes"] != (3 if recipe["variant"] == "repeat" else 2)
            or not 0 < record["params"] <= LIMITS[size]):
        raise ValueError("Wrong label method or model size")
    if recipe["method"] == "fade":
        shares = [row["teacher_share"] for row in record["curve"]]
        factors = [1.] * 10 + [.9, .7, .5, .3, .1] + [0.] * 5
        if len(shares) != 20 or any(not math.isclose(x, recipe["blend"] * y)
                                    for x, y in zip(shares, factors)):
            raise ValueError("Wrong teacher schedule")


def inputs(root, spec, size, *, verify_book=True):
    seeds = spec["seeds"][size]
    if len(seeds) != 3 or len(set(seeds)) != 3 or any(type(s) != int or s < 0 for s in seeds):
        raise ValueError("Expected three distinct seeds")
    book = root / "openings" / f"{size}.json"
    manifest = root / "data/manifest20.json"
    if (digest(manifest) != spec["manifest_sha256"]
            or verify_book and digest(book) != spec["openings"][size]):
        raise ValueError("Wrong opening book or training manifest")
    data = read(manifest)
    shards = [{k: item[k] for k in ("file", "sha256", "rows")} for item in data["shards"]]
    if (len(shards) != 20 or any(item["rows"] != 500000 for item in shards)
            or len({s["sha256"] for s in shards}) != 20):
        raise ValueError("Expected twenty different 500K shards")
    if "backends" not in spec:
        return seeds, book, shards, data["dev"]
    from benchmarks.reporting.rev2_sprint import GPUS
    from benchmarks.training.rev2_accel import MODES
    if (spec["seeds"] != SEEDS or spec["limits"] != LIMITS or spec["schedule"] != SCHEDULE
            or spec["manifest_sha256"] != MANIFEST or spec["suites_sha256"] != SUITES
            or set(spec["backends"]) != set(SEEDS) or spec["snapshots"] != SNAPSHOTS
            or any(s["teacher"] != L1 for s in data["shards"])):
        raise ValueError("Changed confirmation schedule, seeds or data")
    backend = spec["backends"][size]
    cuda = backend["gpu"] is not None
    if (cuda and (backend["gpu"] not in GPUS or backend["mode"] not in MODES
                  or backend["source"] != WORKER or not backend["pilot"])
            or not cuda and backend["mode"] != "ordinary"):
        raise ValueError("Unexpected training backend")
    expected = panel(root.parent, data, shards, cuda)
    if any(backend.get(k) != v for k, v in expected.items()):
        raise ValueError("Unmatched backend manifest or development hash")
    return seeds, book, shards, expected["dev_sha256"]


def check_fit(spec, folder, record, size, seed, arm, shards, dev, teacher, *, complete):
    recipe = spec["candidate"] if arm == "candidate" else ARCHIVE
    check_record(record, recipe, size, seed, shards, dev,
                 teacher=teacher if arm == "candidate" else {})
    if "backends" not in spec:
        return
    from benchmarks.training.rev2 import verify_snapshots
    from benchmarks.training.rev2_accel import MODES
    backend = spec["backends"][size]
    training_params = record["params"] + 33 if record.get("auxiliary") == "regret" else None
    if (record.get("batching", MODES["ordinary"]) != MODES[backend["mode"]]
            or record.get("snapshots") != SNAPSHOTS or "schedule_positions" in record
            or record.get("training_params") != training_params):
        raise ValueError("Wrong batching, snapshots or training head")
    verify_snapshots(folder, record["curve"], SNAPSHOTS)
    if backend["gpu"] is not None:
        return fleet_receipt(folder, backend, fleet_job(size, seed, recipe), record, complete)
    if (folder / "cost.json").exists() or (folder / "receipt.json").exists():
        raise ValueError("Unexpected fleet fit for Mac")


def grade(work, contract, size, out, contract_sha256=None):
    root = work / "v61"
    spec = contract_data(contract, contract_sha256)
    seeds, book, shards, dev = inputs(root, spec, size, verify_book=False)
    teacher = locked_teacher(spec, shards)
    arms = ("candidate", "archive")
    folders = {arm: [root / "runs/confirm" / f"{size}-{arm}-{s}" for s in seeds] for arm in arms}
    development = compare(folders["candidate"], folders["archive"])
    seals = {}
    for arm in arms:
        for seed, folder in zip(seeds, folders[arm], strict=True):
            meta = folder / "model.json"
            seals[folder] = (digest(meta), check_fit(spec, folder, read(meta), size, seed, arm, shards,
                                                    dev, teacher, complete=True))
    if digest(book) != spec["openings"][size]:
        raise ValueError("Wrong opening book")
    out.mkdir(parents=True, exist_ok=True)
    games = aggregate([root / "matches/confirm" / f"{size}-{s}" for s in seeds], book, out / "matches")
    checks = match_checks(games)
    panels = {arm: [] for arm in arms}
    files = []
    for i, seed in enumerate(seeds):
        for arm in arms:
            folder = folders[arm][i]
            meta = folder / "model.json"
            record = read(meta)
            stamp, receipt = seals[folder]
            game = games["by_run"][i]
            opponent = game["candidate" if arm == "candidate" else "opponent"]
            if (digest(meta) != stamp or opponent["metadata_sha256"] != stamp
                    or opponent["weights_sha256"] != record["weights_sha256"]):
                raise ValueError("Match used different weights")
            report = root / "guards/confirm" / (folder.name + ".json")
            raw = read(report)
            if raw["weights_sha256"] != record["weights_sha256"]:
                raise ValueError("Panel used different weights")
            panels[arm].append(validate(work, raw))
            files.append(dict(seed=seed, arm=arm, weights=record["weights_sha256"],
                              metadata=stamp, report=digest(report)))
            if receipt:
                files[-1]["fleet"] = receipt
            print("Replayed", folder.name, flush=True)
    scores = {}
    for metric, (count, margin) in PANELS.items():
        scores[metric] = differences([r[metric] for r in panels["candidate"]],
                                     [r[metric] for r in panels["archive"]], count, margin)
        checks[metric] = scores[metric]["within_margin"]
    match_keys = ("score", "games", "wins", "draws", "losses", "incomplete",
                  "observed_score_bounds", "paired_bootstrap_95pct")
    match = {k: games[k] for k in match_keys}
    match["by_seed"] = [dict(seed=s, **{k: r[k] for k in match_keys})
                        for s, r in zip(seeds, games["by_run"], strict=True)]
    result = dict(size=size, contract_sha256=digest(contract), checks=checks,
                  passed=all(checks.values()), match=match, guardrails=scores,
                  uncertain=[k for k, r in scores.items() if r["within_margin"] and not r["lower_clears_margin"]],
                  development=development, match_sha256=digest(out / "matches/summary.json"), inputs=files)
    if "backends" in spec:
        result["backend"] = spec["backends"][size]
        if result["contract_sha256"] != contract_sha256:
            raise ValueError("Contract changed during grading")
    save(out / "report.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "contract", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--size", choices=tuple(LIMITS), required=True)
    p.add_argument("--contract-sha256", help="Required for a backend-pinned freeze")
    result = grade(**vars(p.parse_args()))
    print(json.dumps({k: result[k] for k in ("checks", "uncertain", "match", "guardrails")}, indent=2))


if __name__ == "__main__":
    main()
