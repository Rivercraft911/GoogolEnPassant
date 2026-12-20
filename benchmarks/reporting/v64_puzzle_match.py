"""Standardize Book's gains on puzzles solved by exactly one of L1-long and Pawn."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import v64_recovery as recovery


SEED = 641145
RIVALS = ("l1", "pawn")


def groups(puzzles, l1, pawn):
    if len(puzzles) != len(l1) or l1.shape != pawn.shape:
        raise ValueError("Different puzzle sets")
    bins = {}
    for i, row in enumerate(puzzles):
        turns, remainder = divmod(len(row["Moves"].split()), 2)
        if remainder or not turns:
            raise ValueError("Invalid puzzle line")
        if l1[i] != pawn[i]:
            key = turns, int(row["Rating"])//100
            cell = bins.setdefault(key, {k: [] for k in RIVALS})
            cell["l1" if l1[i] else "pawn"].append(i)
    shared = [bins[k] for k in sorted(bins) if all(bins[k].values())]
    if not shared:
        raise ValueError("No shared difficulty cells")
    counts = np.array([[len(r[k]) for k in RIVALS] for r in shared])
    weights = counts.min(axis=1)
    available = [int((l1 & ~pawn).sum()), int((pawn & ~l1).sum())]
    coverage = {k: dict(used=int(counts[:, i].sum()), available=available[i],
                        effective=1/float((((weights/weights.sum())**2)/counts[:, i]).sum()))
                for i, k in enumerate(RIVALS)}
    return shared, weights/weights.sum(), dict(cells=len(shared), all_cells=len(bins), **coverage)


def changes(cells, weights, old, new, rng):
    means, samples = {}, {}
    for rival in RIVALS:
        before = after = 0.
        series = np.zeros(recovery.DRAWS)
        for cell, weight in zip(cells, weights, strict=True):
            rows = cell[rival]
            a, b = old[rows], new[rows]
            n = len(rows)
            before += weight*a.mean()
            after += weight*b.mean()
            lost, won = (a & ~b).sum(), (b & ~a).sum()
            counts = rng.multinomial(n, np.array([lost, won, n-lost-won])/n, size=len(series))
            series += weight*(counts[:, 1]-counts[:, 0])/n
        means[rival] = dict(before=float(before), after=float(after), change=float(after-before),
                            ci95=np.quantile(series, [.025, .975]).tolist())
        samples[rival] = series
    gap = means["l1"]["change"] - means["pawn"]["change"]
    means["l1_minus_pawn"] = dict(change=gap, ci95=np.quantile(
        samples["l1"]-samples["pawn"], [.025, .975]).tolist())
    return means


def compare(puzzles, flags):
    x = {k: recovery.binary(row, len(puzzles)) for k, row in flags.items()}
    cells, weights, coverage = groups(puzzles, x["l1"], x["pawn"])
    rng = np.random.default_rng(SEED)
    pairs = [(2, 10)] + [(10, m) for m in (30, 60) if m in x]
    results = {f"{b}m-{a}m": changes(cells, weights, x[a], x[b], rng) for a, b in pairs}
    return dict(coverage=coverage, comparisons=results)


def run(work, through):
    prior = work/f"v64/scale-eval/book-{recovery.SEED}-recovery-{through}m.json"
    report, puzzles, flags = recovery.measure(work, through)
    if report != read(prior):
        raise ValueError("Different recorded puzzle results")
    return dict(role="development", seed=recovery.SEED, through=through, source=digest(prior),
                bootstrap_seed=SEED, draws=recovery.DRAWS, rating_width=100, **compare(puzzles, flags))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--through", type=int, choices=recovery.SCHEDULES, required=True)
    args = parser.parse_args()
    data = run(args.work.resolve(), args.through)
    out = args.work/f"v64/scale-eval/book-{recovery.SEED}-matched-{args.through}m.json"
    save(out, data)
    print(out, digest(out))


if __name__ == "__main__":
    main()
