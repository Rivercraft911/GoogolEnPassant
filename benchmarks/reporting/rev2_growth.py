"""Compare each 10M player with its own 5M snapshot on the V63 development book."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.evaluation import rev2_league as league
from benchmarks.evaluation.rev2_matches import digest, grouped_interval, read, save
from benchmarks.reporting.rev2_selection import assemble, checkpoint, metric
from benchmarks.training.rev2_matrix import SEEDS
from benchmarks.training.rev2_study import opening_scores, paired_gain


ARMS = ("echo", "archive", "depth_mix")


def link(final, early, seeds, size):
    """Require the exact parent and saved weights, including each original snapshot digest."""
    if set(final) != set(early) or set(final) != set(ARMS) or list(SEEDS[size, 10]) != seeds:
        raise ValueError("Wrong growth roster or seed pair")
    for name in ARMS:
        for seed in seeds:
            parent, child = (d[name][seed].parent for d in (final, early))
            if child != parent / "at-5000000":
                raise ValueError("Snapshot belongs to a different trial")
            a, b = checkpoint(parent), checkpoint(child)
            row = read(child / "model.json")
            if (b["parent"] != a["metadata"] or b["schedule_positions"] != 10_000_000
                    or row["size"] != size or row["positions"] != 5_000_000
                    or a["seed"] != seed or b["seed"] != seed or a["weights"] == b["weights"]):
                raise ValueError("Different training schedule, seed or weights")


def league_data(work, tag, stages):
    root = work / "v63"
    folder = root / "league" / (tag + "-final")
    plan = root / "plans" / (tag + "-arms.json")
    data = assemble(work, plan, "echo", folder, "final", stages)
    players, stamps, seeds = league.roster(read(plan), "echo")
    if any(data["seeds"] != seeds or [v["metadata"] for v in arm["fits"]] !=
           [stamps[k][str(s)] for s in seeds] for k, arm in data["players"].items()):
        raise ValueError("Modified development inputs")
    return folder, data, players, stamps


def movement(folders, reports, key, families):
    """Keep 5M and 10M paired on both color assignments of each opening."""
    arrays, results = [], []
    for folder, report in zip(folders, reports, strict=True):
        row = report["scores"][key]
        path = folder / key
        pooled = path / "pooled/summary.json"
        if digest(pooled) != row["receipt"]:
            raise ValueError("Different game archive")
        data = opening_scores([path / str(s) for s in report["seeds"]], read(pooled))
        np.testing.assert_allclose(data.mean(1), row["by_seed"])
        np.testing.assert_allclose(data.mean((0, 1)), row["bounds"])
        arrays.append(data)
        results.append(row)
    early, late = arrays
    return dict(at_5m=results[0], at_10m=results[1], change=paired_gain(late, early, families))


def verify_direct(out, request, families, pairs):
    direct = read(out / "direct.json")
    if set(direct) != {f"{x}-vs-{y}" for x, y in pairs}:
        raise ValueError("Missing direct comparison")
    for k, row in direct.items():
        folder = out / k
        report = read(folder / "pooled/summary.json")
        scores = opening_scores([folder / str(s) for s in request["seeds"]], report)
        result = dict(grouped=dict(grouped_interval(scores.mean(0), families), plies=4),
                      bounds=scores.mean((0, 1)).tolist(), by_seed=scores.mean(1).tolist())
        if row != metric(out, k, result, request) or row["games"] != 4 * len(families):
            raise ValueError("Changed direct comparison")
    return direct


def run(work, out, size, stage, workers):
    openings, fingerprint, families = league.opening_book(work, "final")
    name = "short-" + size
    stages = ["primary", "rivals"] if stage == "report" else ["primary"]
    a, earlier, five, first = league_data(work, name + "-5m", stages)
    b, later, ten, last = league_data(work, name, stages)
    seeds = later["seeds"]
    if earlier["seeds"] != seeds:
        raise ValueError("Unpaired seeds")
    link(ten, five, seeds, size)
    pairs = [(k, k + "_5m") for k in ARMS]
    players = {**ten, **{k + "_5m": v for k, v in five.items()}}
    stamps = {**last, **{k + "_5m": v for k, v in first.items()}}
    request = dict(seeds=seeds, control="echo", models=stamps, openings_sha256=fingerprint)
    out.mkdir(exist_ok=True, parents=True)
    save(out / "inputs.json", request)
    stops = [work / v / "control/STOP" for v in ("v27", "v61", "v62", "v63")]
    stops.extend([work / "v61/STOP", out / "STOP"])
    league.check_stops(stops)
    if stage == "direct":
        result = league.play_stage(out, pairs, players, dict(request, book="final"),
                                   openings, families, {}, stops, workers, True)
        direct = {k: metric(out, k, v, request) for k, v in result["scores"].items()}
        save(out / "direct.json", direct)
        return direct

    direct = verify_direct(out, request, families, pairs)
    keys = [f"{k}-vs-{r}" for k in ARMS for r in ("pawn", "l1")]
    keys += ["archive-vs-echo", "depth_mix-vs-echo", "depth_mix-vs-archive"]
    changes = {k: movement((a, b), (earlier, later), k, families) for k in keys}
    doc = dict(role="development", book="final", size=size, **request, direct=direct, comparisons=changes)
    save(out / "growth.json", doc)
    return {k: v["change"] for k, v in changes.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--size", choices=("blunder", "book"), required=True)
    p.add_argument("--stage", choices=("direct", "report"), required=True)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = p.parse_args()
    rows = run(args.work.resolve(), args.out.resolve(), args.size, args.stage, args.workers)
    for key, row in rows.items():
        print(key, row["bounds"], flush=True)


if __name__ == "__main__":
    main()
