"""Compare equal-length Blunder runs with 10M fresh rows or two passes over 5M."""

import argparse
from pathlib import Path

import chess
import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_dev_checks as dev, rev2_matches as matches
from benchmarks.evaluation.rev2_league import opening_book, RIVALS
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting.rev2_comparison import paired
from benchmarks.reporting.rev2_gate import contract_data
from benchmarks.reporting.rev2_secondary import SCORES, paired_change
from benchmarks.training.rev2_revisit import SEEDS, audited, replay_spec, validate_result
from benchmarks.training.rev2_study import opening_scores


def players(work, root, spec):
    choices = {"fresh": [], "repeat": []}
    for seed in SEEDS:
        parent, _, fresh, _, _ = audited(work, root, spec, seed)
        base = root / str(seed)
        repeat = read(base / "repeat/model.json")
        validate_result(repeat, replay_spec(read(base / "midpoint.json")["spec"], base), fresh)
        for arm, folder, meta in (("fresh", parent, fresh), ("repeat", base / "repeat", repeat)):
            check(folder / "model.safetensors", meta["weights_sha256"])
            check(folder / "predictions.npz", meta["predictions_sha256"])
            choices[arm].append(folder)
    return choices


def games(work, root, roster, guard):
    stats, values, gains = {}, {}, {}
    weights = {arm: [path / "model.safetensors" for path in paths] for arm, paths in roster.items()}
    for k in ("pawn", "l1"):
        path, sha = RIVALS[k]
        weights[k] = [check(work / path, sha)] * len(SEEDS)
    for rival in ("repeat", "pawn", "l1"):
        name = "extra" if rival == "repeat" else "final"
        book, sha, families = opening_book(work, name)
        for player in (("fresh",) if rival == "repeat" else ("fresh", "repeat")):
            case = f"{player}-vs-{rival}"
            folder = root / "games" / case
            paths = [folder / str(seed) for seed in SEEDS]
            for path, a, b in zip(paths, weights[player], weights[rival], strict=True):
                guard()
                matches.run(a, b, book, path)
            report = matches.aggregate(paths, book, folder / "pooled", group_plies=4)
            values[case] = opening_scores(paths, report)
            np.testing.assert_allclose(values[case].mean((0, 1)), report["observed_score_bounds"])
            stats[case] = dict(book=name, openings_sha256=sha, receipt=digest(folder / "pooled/summary.json"),
                               grouped=matches.grouped_interval(values[case].mean(0), families),
                               by_seed=values[case].mean(1).tolist(), **{k: report[k] for k in SCORES})
            print(case, report["observed_score_bounds"], flush=True)
        if rival != "repeat":
            gains[rival] = paired_change(values["fresh-vs-" + rival], values["repeat-vs-" + rival],
                                         families, SEEDS)
    return dict(scores=stats, fresh_minus_repeat=gains)


def panels(work, root, roster, guard):
    checks = dev.panels(work)
    protocol = dict(sources=dev.SOURCES, evaluator=digest(Path(dev.__file__)), device="cpu",
                    mlx=mx.__version__, numpy=np.__version__, chess=chess.__version__)
    records, outcomes = {}, {}
    for arm, paths in roster.items():
        records[arm], outcomes[arm] = [], []
        for folder in paths:
            guard()
            record, cases = dev.score(folder, read(folder / "model.json"), checks, root / "panels", protocol)
            records[arm].append(record)
            outcomes[arm].append(cases)
    comparisons = {k: paired(*[[row[k] for row in outcomes[name]] for name in ("fresh", "repeat")])
                   for k in outcomes["fresh"][0]}
    return dict(fits=records, fresh_minus_repeat=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--stage", choices=["games", "panels", "all"], default="all")
    args = parser.parse_args()
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550 * 2**20)
    root = args.work / "v63/revisit" / args.contract_sha256
    spec = contract_data(args.contract, args.contract_sha256)

    def guard():
        if (root / "STOP").exists() or (args.work / "v63/control/STOP").exists():
            raise SystemExit("Stop requested")

    guard()
    roster = players(args.work, root, spec)
    report = dict(contract=args.contract_sha256, role="development", size="blunder", seeds=SEEDS,
                  visits=10_000_000, rows=dict(fresh=10_000_000, repeat=5_000_000),
                  metadata={arm: [digest(p / "model.json") for p in paths] for arm, paths in roster.items()})
    for task in (games, panels):
        if args.stage in ("all", task.__name__):
            report[task.__name__] = task(args.work, root, roster, guard)
    output = "report" if args.stage == "all" else args.stage
    save(root / (output + ".json"), report)


if __name__ == "__main__":
    main()
