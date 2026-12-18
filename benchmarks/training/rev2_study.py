"""Validate by default. Opt in to one matched local study or to its development games."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_suites import key_at
from benchmarks.data.rev2_labels import bind
from benchmarks.data.rev2_sprint import MANIFEST
from benchmarks.evaluation.rev2_matches import L1, PAWN, aggregate, digest, grouped_interval, read, run, save
from benchmarks.evaluation.rev2_teacher_audit import validate
from benchmarks.reporting.rev2_comparison import check_match
from benchmarks.training import rev2_future as forecast
from benchmarks.training.rev2 import fit, select
from benchmarks.training.rev2_confirm import trainer_lock
from benchmarks.training.rev2_regret import WEIGHT


OPENINGS = "6d633eaa51492aa8c1e87b8d22e5e069bc3db7ed82421ab5a49f50f9db6f4de0"
FUTURE = {"blunder": "9e6e017390b968a38930564ea916f4b3947d522b5e29e624c0123c8007a50cd7",
          "book": "c8e394e7fcb56060849e9d191f8c8d6943ff6362de4efcedf764503dc500f4b1"}
EXPERIMENTS = {
    "teacher": (("l1_student", "bt4"), (("bt4", "l1_student"), ("bt4", "pawn"),
                ("l1_student", "pawn"), ("bt4", "l1"), ("l1_student", "l1"))),
    "regret": (("bt4", "regret", "regret_shuffled"), (("regret", "bt4"), ("regret", "regret_shuffled"))),
    "forecast": (forecast.ARMS, (("features", "scalar"), ("features", "shuffled"), ("features", "parent"))),
}
SCHEDULE = dict(variant="echo", batch=512, warmup=256, blend=.8, positions=5_000_000,
                snapshots=[1_000_000, 3_000_000])


def recipe(arm, labels, path):
    if arm == "l1_student":
        return dict(SCHEDULE)
    if arm not in ("bt4", "regret", "regret_shuffled") or not labels:
        raise ValueError("Require verified BT4 labels for this arm")
    return dict(SCHEDULE, auxiliary="none" if arm == "bt4" else arm,
                label_manifest=path, labels_sha256=labels["labels_sha256"])


def prepare(work, study, size):
    root = work / "v63"
    data = root / "future" / size
    models = root / "studies" / ("forecast" if study == "forecast" else "from-scratch")
    parent = work.parent / "releases/v1.0.0" / (size + ".safetensors")
    openings = root / "openings"
    book = read(check(openings / "manifest.json", OPENINGS))["books"]["screen"]
    screen = check(openings / "screen.json", book["sha256"])
    arms, pairs = EXPERIMENTS[study]
    seeds = [6331, 6332] if study == "forecast" else [6341, 6342]
    rivals = {}
    info = dict(size=size, study=study, seeds=seeds, arms=list(arms), pairs=[list(p) for p in pairs],
                starts=len(book["categories"]), families=book["families"], book=book["sha256"],
                games=2 * len(seeds) * len(pairs) * len(book["categories"]))
    if study == "forecast":
        stamp = FUTURE[size]
        check(data / "manifest.json", stamp)
        meta, train, dev = forecast.panels(data)
        rivals["parent"] = check(parent, meta["parent"]["weights_sha256"])
        info.update(forecast_sha256=stamp, positions=len(train["x"]), diagnostic=len(dev["x"]),
                    batch=64, rate=.00003, fit_device="cpu", ready=True)
    else:
        validate(root)
        manifest = check(work / "v61/data/manifest20.json", MANIFEST)
        selected, dev = select(manifest, SCHEDULE["positions"])
        check(work / "v59/panel/dev.npz", dev)
        for shard in selected:
            check(manifest.parent / shard["file"], shard["sha256"])
        path = root / "labels/5m/bt4.json"
        labels = {}
        if path.exists():
            if len(read(path)["shards"]) != len(selected):
                raise ValueError("Expected a separate 5M teacher manifest")
            labels, _ = bind(path, selected)
        if study == "teacher":
            rivals["l1"] = check(work / "v23/kilroy/weights.safetensors", L1)
            rivals["pawn"] = check(work / "weights/pawn-1m.safetensors", PAWN)
        info.update(**SCHEDULE, fit_device="metal", manifest=MANIFEST, dev=dev, ready=bool(labels),
                    teacher=labels, required="v63/labels/5m/bt4.json", shards=selected)
    return info, models, rivals, screen


def train(work, info, models, rivals, guard):
    size = info["size"]
    if info["study"] == "forecast":
        mx.set_default_device(mx.cpu)
        forecast.run(work / "v63/future" / size, rivals["parent"], models, seeds=info["seeds"],
                     batch=info["batch"], rate=info["rate"], guard=guard)
        return
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(550 * 2**20)
    with trainer_lock(work):
        for i, seed in enumerate(info["seeds"]):
            for arm in (info["arms"] if i == 0 else reversed(info["arms"])):
                guard()
                inputs = recipe(arm, info["teacher"], work / info["required"])
                fit(work / "v61/data/manifest20.json", work / "v59/panel/dev.npz",
                    models / f"{size}-{arm}-{seed}", size=size, seed=seed, check=guard, **inputs)
                mx.clear_cache()


def players(work, info, models, rivals, seed):
    result, reference = dict(rivals), None
    for arm in info["arms"]:
        path = models / f"{info['size']}-{arm}-{seed}" / "model.safetensors"
        row = read(path.with_suffix(".json"))
        check(path, row["weights_sha256"])
        expected = dict(seed=seed, size=info["size"], positions=info["positions"], variant="echo",
                        batch=info["batch"], inference="rev2", passes=2, mlx=mx.__version__)
        if info["study"] == "forecast":
            expected.update(arm="future_" + arm, forecast_sha256=info["forecast_sha256"],
                            rate=info["rate"], optimizer="adam", precision="fp32", steps=64)
            if (row["parent"]["weights_sha256"] != digest(rivals["parent"])
                    or reference and reference["order"] != row["order"]):
                raise ValueError("Unmatched forecast parent or shuffle")
        else:
            inputs = recipe(arm, info["teacher"], work / info["required"])
            teacher = info["teacher"] if arm != "l1_student" else {}
            aux = inputs.get("auxiliary", "none")
            expected.update(**SCHEDULE, optimizer="muon", precision="bf16", dev_sha256=info["dev"],
                            shards=info["shards"],
                            steps=9770, labels_sha256=teacher.get("labels_sha256"),
                            teacher_export=teacher.get("teacher_export"),
                            auxiliary_weight=None if aux == "none" else WEIGHT)
            if (row.get("auxiliary", "none") != aux or row.get("teacher_adjustment", "raw") != "raw"
                    or row.get("order_seed", seed) != seed or "arm" in row):
                raise ValueError("Unexpected objective or shuffle")
            if reference:
                check_match(reference, row)
        if any(row.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Unmatched {arm} recipe")
        result[arm] = path
        reference = row
    return result


def opening_scores(paths, report):
    """Recover per-opening score bounds from the blocks just replayed by aggregate."""
    result = []
    for path, row in zip(paths, report["by_run"], strict=True):
        bounds = []
        for name, stamp in sorted(row["blocks_sha256"].items()):
            for game in read(check(path / name, stamp))["games"]:
                white = game["candidate_white"]
                score = {"1-0": float(white), "0-1": float(not white), "1/2-1/2": .5,
                         "*": None}[game["result"]]
                bounds.append([0., 1.] if score is None else [score, score])
        scores = np.asarray(bounds).reshape(-1, 2, 2).mean(1)
        np.testing.assert_allclose(scores.mean(0), row["observed_score_bounds"])
        result.append(scores)
    return np.stack(result)


def paired_gain(candidate, control, families):
    """Subtract within the same seed and opening before resampling whole families."""
    if candidate.shape != control.shape or candidate.shape != (2, len(families), 2):
        raise ValueError("Expected two matched seeds and both bounds per opening")
    changes = candidate - control[..., ::-1]
    return dict(bounds=changes.mean((0, 1)).tolist(), by_seed=changes.mean(1).tolist(),
                grouped=grouped_interval(changes.mean(0), families))


def play(work, info, models, rivals, screen, folder, guard):
    """Keep seeds, colors and openings paired. Use the four-ply interval for decisions."""
    roster = [players(work, info, models, rivals, seed) for seed in info["seeds"]]
    scores, transfer = {}, {}
    for a, b in info["pairs"]:
        key = f"{a}-vs-{b}"
        paths = []
        for seed, group in zip(info["seeds"], roster, strict=True):
            guard()
            dest = folder / key / str(seed)
            run(group[a], group[b], screen, dest)
            paths.append(dest)
        guard()
        report = aggregate(paths, screen, folder / key / "pooled", group_plies=4)
        if report["grouped"]["families"] != info["families"]:
            raise ValueError("Development opening families changed")
        scores[key] = dict(bounds=report["observed_score_bounds"], grouped=report["grouped"],
                           by_seed=[r["observed_score_bounds"] for r in report["by_run"]])
        if b in ("pawn", "l1"):
            transfer[a, b] = opening_scores(paths, report)
        print(key, scores[key], flush=True)
    if info["study"] == "teacher":
        families = [key_at(line, 4) for line in read(screen)]
        for opponent in ("pawn", "l1"):
            scores["change_vs_" + opponent] = paired_gain(
                transfer["bt4", opponent], transfer["l1_student", opponent], families)
    save(folder / "scores.json", scores)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--size", choices=tuple(FUTURE), required=True)
    p.add_argument("--study", choices=tuple(EXPERIMENTS), required=True)
    p.add_argument("--execute", choices=("fit", "matches"))
    args = p.parse_args(argv)
    work = args.work.resolve()
    root = work / "v63/studies" / f"{args.size}-{args.study}"

    def guard():
        stops = [work / name / "control/STOP" for name in ("v27", "v61", "v62", "v63")]
        if any(path.exists() for path in (*stops, work / "v61/STOP", root / "STOP")):
            raise InterruptedError("Study stopped")
    if args.execute:
        guard()
    info, models, rivals, screen = prepare(work, args.study, args.size)
    print(json.dumps(info, indent=2), flush=True)
    if not args.execute:
        return
    if not info["ready"]:
        p.error("The matched trial needs the verified 5M BT4 cache")
    guard()
    root.mkdir(parents=True, exist_ok=True)
    save(root / "request.json", info)
    if args.execute == "fit":
        train(work, info, models, rivals, guard)
    else:
        play(work, info, models, rivals, screen, root, guard)


if __name__ == "__main__":
    main()
