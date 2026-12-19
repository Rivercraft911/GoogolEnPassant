"""How often do two disjoint sets of self-play finishes prefer the same move?"""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.selfplay.rev2_question import DRAWS, receipt, shards

SOURCE = "ef79330899b07cda7549ba0efcbbdcd71b65d265292cfea4a726706e9d098a07"
SEED, RESAMPLES = 624021, 20000


def margins(points, student):
    """One observation pairs both proposals against each rival using the same random stream."""
    if (points.shape != (len(student), 4, 2, 2) or not np.isin(points, [0., .5, 1.]).all()
            or student.ndim != 1 or not np.isin(student, [0, 1]).all()):
        raise ValueError("Expected two proposals and two rivals for each of four repeats")
    diff = points[:, :, 1, :].astype(float)-points[:, :, 0, :]
    return diff.mean(axis=2) * (2*student.astype(int)-1)[:, None]


def split(values):
    """Count all six ways to choose two repeats first. The complementary two are the test."""
    if values.ndim != 2 or values.shape[1] != 4 or not np.isfinite(values).all():
        raise ValueError("Expected complete decisions")
    sums = np.stack([values[:, a]+values[:, b] for a, b in combinations(range(4), 2)], axis=1)
    other = sums[:, ::-1]
    same = (sums*other > 0).sum(1)
    reverse = (sums*other < 0).sum(1)
    tied = ((sums != 0) & (other == 0)).sum(1)
    avg = values.mean(1)
    return np.column_stack([same, reverse, tied, avg, np.square(avg), values.var(1, ddof=1)])


def estimates(totals, n):
    """Estimate the share of observed variation due to differences between expected margins."""
    same, reverse, tied, first, second, error = totals.T
    selected = same + reverse + tied
    if n < 2 or np.any(selected <= 0):
        raise ValueError("Too few distinct move preferences")
    variance = (second - first**2 / n) / (n-1)
    noise = error / n
    if np.any(variance <= 0):
        raise ValueError("No observed margin variation")
    # Preserve negative estimates in a weak or very small sample.
    signal = variance - noise / 4
    return dict(selected=selected/(n*6), same=same/selected, reverse=reverse/selected, tied=tied/selected,
                margin=first/n, observed_variance=variance, noise_per_repeat=noise,
                signal_variance=signal, share=signal/variance)


def describe(values, late, *, draws=RESAMPLES, guard=lambda: None):
    """Resample decisions, keeping the four repeats and both opponents together."""
    if late.shape != (len(values),) or late.dtype != bool or len(values) != 2*late.sum() or draws < 2:
        raise ValueError("Expected equal numbers of late and other positions")
    rows = split(values)
    rng = np.random.default_rng(SEED)
    data = dict(late=rows[late], other=rows[~late])
    replicas = {}
    for key, group in data.items():
        sums = np.empty((draws, group.shape[1]))
        for i in range(0, draws, 64):
            guard()
            batch = sums[i:i+64]
            ids = rng.integers(len(group), size=(len(batch), len(group)))
            batch[:] = group[ids].sum(axis=1)
        replicas[key] = sums
    replicas["all"] = replicas["late"] + replicas["other"]
    result = {}
    for key, group in dict(data, all=rows).items():
        totals = group.sum(0)
        obs = estimates(totals, len(group))
        sampled = estimates(replicas[key], len(group))
        result[key] = dict(positions=len(group), splits=len(group)*6, outcomes=list(map(int, totals[:3])),
                           means={k: float(v) for k, v in obs.items()},
                           ci95={k: np.quantile(v, [.025, .975]).tolist() for k, v in sampled.items()})
    return result


def traces(folder, spec, guard):
    """Reconcile all accepted continuations with the frozen replay receipts."""
    selection = read(check(folder/"selection.json", spec["source"]))
    cases = read(check(folder/"cases.json", selection["cases"]))
    outcomes, reasons, seen = Counter(), Counter(), set()
    for path, job, _ in shards(folder/"draws", spec["source"], cases):
        guard()
        check(path.with_suffix(".verified"), spec["receipts"][path.name])
        proof = receipt(path, job)
        seen.add(path.name)
        lines = [line for g in read(path)["games"] for pair in g.get("branches", []) for line in pair]
        if len(lines) != 4*sum(isinstance(r, list) for r in proof["outcomes"]):
            raise ValueError("Partial set of rival finishes")
        if sum(len(row["moves"]) for row in lines) != proof["plies"]:
            raise ValueError("Unexpected continuation length")
        outcomes.update(games=len(lines), plies=proof["plies"])
        reasons.update(row["reason"] for row in lines)
    if seen != set(spec["receipts"]) or outcomes["plies"] != spec["plies"]:
        raise ValueError("Incorrect play volume")
    return dict(outcomes, terminations=dict(reasons), starts=len(cases), blocks=len(seen))


def run(work):
    root = work/"v63/question"

    def guard():
        if any((work/p/"STOP").exists() for p in ("v63/control", "v63/question", "v27/control")):
            raise InterruptedError("Repeatability check stopped")

    guard()
    spec = read(check(root/"outcomes.json", SOURCE))
    volume = traces(root, spec, guard)
    with np.load(check(root/"outcomes.npz", spec["sha256"]), allow_pickle=False) as d:
        x, late = margins(d["terminal"], d["student"]), d["late"]
        if (len(x) != spec["retained"] or len(np.unique(d["game"])) != len(x)
                or not np.array_equal(np.count_nonzero(d["x"], 1) <= 12, late)
                or x.mean() != spec["effects"]["student_vs_l1"]["points"]):
            raise ValueError("Different decisions or scoring perspective")
    results = describe(x, late, guard=guard)
    return dict(source=SOURCE, array=spec["sha256"], code=digest(Path(__file__)),
                draws=RESAMPLES, seed=SEED, repeats=len(DRAWS), volume=volume, results=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    args = p.parse_args()
    out = args.work/"v63/question/repeatability.json"
    save(out, run(args.work))
    print(out.name, digest(out))


if __name__ == "__main__":
    main()
