"""Join the two V63 development replications, keeping common starts paired.

Run after rev2_selection has recorded each 10M three-player league. Only
development inputs are used. The separate sealed grades never enter this file.
"""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.evaluation import rev2_league as league
from benchmarks.evaluation.rev2_matches import read, save, digest, grouped_interval, DRAWS
from benchmarks.reporting.rev2_selection import assemble
from benchmarks.training.rev2_matrix import SEEDS
from benchmarks.training.rev2_study import opening_scores


SIZES = ("blunder", "book")


def joint(a, b, families):
    """Rows are (seed, opening, score bound), already averaged across colors."""
    if not families or any(v.shape != (2, len(families), 2) or not np.isfinite(v).all()
                           or (v[..., 0] > v[..., 1]).any() for v in (a, b)):
        raise ValueError("Expected two paired seeds at each size and valid opening bounds")
    combined = np.stack((a, b)).mean((0, 1))
    return dict(bounds=combined.mean(0).tolist(), grouped=grouped_interval(combined, families),
                by_size={size: block.mean((0, 1)).tolist() for size, block in zip(SIZES, (a, b))})


def compare(size, report, folder, challenger, families):
    seeds = list(SEEDS[size, 10])
    expected = {"echo", "archive", challenger}
    if (len(expected) != 3 or set(report["players"]) != expected
            or report["seeds"] != seeds or report["control"] != "echo" or report["book"] != "final"):
        raise ValueError("Unmatched replication roster")
    recipes = {}
    for name, info in report["players"].items():
        row = info["recipe"]
        if row["size"] != size or row["positions"] != 10_000_000 or "schedule_positions" in row:
            raise ValueError("Expected final 10M players of the requested size")
        recipes[name] = dict(variant=row["variant"], blend=row["blend"],
                             method=row.get("teacher_adjustment", "raw"),
                             auxiliary=row.get("auxiliary", "none"),
                             teacher=row.get("teacher_export"), passes=row["passes"])
    for name, blend in (("echo", .8), ("archive", 0.)):
        if recipes[name] != dict(variant="echo", blend=blend, method="raw", auxiliary="none",
                                 teacher=None, passes=2):
            raise ValueError("Expected ordinary archive and L1 Echo controls")

    def load(first, second):
        key = f"{first}-vs-{second}"
        received = report["scores"][key]
        path = folder / key
        pooled = path / "pooled/summary.json"
        if digest(pooled) != received["receipt"]:
            raise ValueError("Changed match receipt")
        scores = opening_scores([path / str(seed) for seed in seeds], read(pooled))
        np.testing.assert_allclose(scores.mean(1), received["by_seed"])
        np.testing.assert_allclose(scores.mean((0, 1)), received["bounds"])
        if grouped_interval(scores.mean(0), families)["paired_bootstrap_95pct"] != received["interval"]:
            raise ValueError("Inconsistent opening groups")
        return scores

    direct = load(challenger, "echo")
    echo_archive = 1 - load("archive", "echo")[..., ::-1]
    other_archive = load(challenger, "archive")
    measures = dict(challenger_vs_echo=direct, echo_vs_archive=echo_archive,
                    challenger_vs_archive=other_archive,
                    change_vs_archive=other_archive - echo_archive[..., ::-1])
    for key in league.RIVALS:
        measures["change_vs_" + key] = load(challenger, key) - load("echo", key)[..., ::-1]
    return recipes, measures


def summarize(work, reports, challenger):
    root = work / "v63"
    _, opening_id, families = league.opening_book(work, "final")
    measurements, receipts, reference = [], {}, None
    for size in SIZES:
        tag = "short-" + size
        folder = root / "league" / (tag + "-final")
        roster = root / "plans" / (tag + "-arms.json")
        path = reports / f"v63-{tag}-final.json"
        data = assemble(work, roster, "echo", folder, "final", ["primary", "rivals", "stockfish"], tag)
        if data != read(path):
            raise ValueError("Published development result differs from local evidence")
        recipes, scores = compare(size, data, folder, challenger, families)
        if reference is not None and recipes != reference:
            raise ValueError("Different targets or architectures between sizes")
        reference = recipes
        measurements.append(scores)
        receipts[size] = digest(path)
    first, second = measurements
    pooled = {key: joint(first[key], second[key], families) for key in first}
    return dict(role="development", challenger=challenger, recipes=reference,
                openings=opening_id, starts=len(families), draws=DRAWS, receipts=receipts, paired=pooled)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--reports", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    p.add_argument("--challenger", required=True)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    result = summarize(args.work.resolve(), args.reports, args.challenger)
    save(args.out, result)
    print(result["paired"]["challenger_vs_echo"])


if __name__ == "__main__":
    main()
