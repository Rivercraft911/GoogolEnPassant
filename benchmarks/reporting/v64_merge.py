"""Measure what a checkpoint average recovers against the same-budget decayed Book."""

import argparse
from pathlib import Path

import mlx.core as mx

from benchmarks.evaluation import v64_endpoints as dev
from benchmarks.evaluation.rev2_matches import digest, save
from benchmarks.reporting.v64_variants import evaluate
from benchmarks.training import v64_merge as study


def grade(report):
    fits, games = report["fits"], report["games"]
    control, raw, merged = (fits[k]["kl"] for k in ("control", "raw", "merged"))
    gains = report["comparisons"]["merged"]
    gap = raw-control
    lower = {k: record["paired_bootstrap_95pct"][0] for k, record in games["changes"]["merged"].items()}
    if set(lower) != {"l1", "pawn"}:
        raise ValueError("Missing fixed rival")
    direct = games["direct"]["merged"]["grouped"]["paired_bootstrap_95pct"][0]
    margins = {"puzzles": -.01, "draws": -.02, "wins": -.02}
    return dict(gap_closed=(raw-merged)/gap if gap > 0 else None,
                policy=merged < raw and gains["kl"]["ci95"][1] <= .002,
                direct=direct >= .45, transfer=min(lower.values()) >= -.05,
                panels={k: gains[k]["ci95"][0] > margin for k, margin in margins.items()})


def run(work, seed, budget):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    _, root = study.log.storage(work, seed, study.DONORS[budget])

    def stop():
        dev.guard(work)
        study.scale.guard(work, root)

    stop()
    fits, method = study.prepare(work, seed, budget)
    data = evaluate(work, seed, fits, stop, f"merge{budget}m", loss_only=("raw",))
    return dict(millions=budget, method=method, criteria=grade(data), **data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=6411)
    parser.add_argument("--budget", type=int, required=True, choices=tuple(study.DONORS))
    args = parser.parse_args()
    work = args.work.resolve()
    result = run(work, args.seed, args.budget)
    dest = work/f"v64/scale-eval/book-{args.seed}-merge-{args.budget}m.json"
    save(dest, result)
    print(dest, digest(dest), result["criteria"])


if __name__ == "__main__":
    main()
