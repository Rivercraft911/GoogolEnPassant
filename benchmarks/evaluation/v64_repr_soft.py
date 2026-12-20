"""Bound the change in move choice after replacing full soft replies with marginals.

For each V25 root, grade only as many terms as necessary to decide if the
two distributions reverse the expected ranking by at least 0.025 each way.
"""
import argparse
from pathlib import Path

import chess
import numpy as np

from benchmarks.data.v64_repr import BATCH, QUERY, cached, guard, training_pairs
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.evaluation.v64_repr import BUDGETS, OPTIONS, STOCKFISH, engine_for, grade, reconstruct


MARGIN = .025


def chunks(rows, n):
    """Require complete blocks, including on Python 3.11."""
    return zip(*[iter(rows)] * n, strict=True)


def verdict(lower, upper, *, margin=MARGIN, final=False):
    """Bounds on (joint gap, projected gap, difference in gaps), all in A minus B."""
    a, b, c = lower
    x, y, z = upper
    if a >= margin and y <= -margin:
        return 1
    if x <= -margin and b >= margin:
        return -1
    tol = 1e-12
    positive = x >= margin - tol and b <= -margin + tol and z >= 2 * margin - tol
    negative = a <= -margin + tol and y >= margin - tol and c <= -2 * margin + tol
    if final or not (positive or negative):
        return 0
    return None


def certify(joint, projected, scorer):
    """Exact interval screening. Unqueried move values can take any value in [0, 1]."""
    for vectors in (joint, projected):
        if len(vectors) != 2 or any(p.ndim != 1 or not np.isfinite(p).all()
                                    or (p < 0).any() or abs(p.sum()-1.) > 1e-9 for p in vectors):
            raise ValueError("Expected two normalized legal distributions")
    if any(p.shape != q.shape for p, q in zip(joint, projected, strict=True)):
        raise ValueError("Mismatched support")
    p, q = (np.concatenate((a, -b)) for a, b in (joint, projected))
    weights = np.stack((p, q, p-q))
    # Tighten the TV bound and the independent gap bounds together.
    order = np.argsort(-np.abs(p-q) - .2 * np.maximum(np.abs(p), np.abs(q)), kind="stable")
    lo = np.minimum(weights, 0).sum(1)
    hi = np.maximum(weights, 0).sum(1)
    complete = np.zeros(3)
    for n in range(len(order)+1):
        if n == len(order):
            lo = hi = complete
        state = verdict(lo, hi, final=n == len(order))
        if state is not None:
            return dict(sign=state, calls=n, lower=lo.tolist(), upper=hi.tolist())
        idx = int(order[n])
        side = int(idx >= len(joint[0]))
        value = scorer(side, idx-side*len(joint[0]))
        if not 0 <= value <= 1:
            raise ValueError("Invalid grade")
        step = weights[:, idx]
        complete += step * value
        lo += step * value - np.minimum(step, 0)
        hi += step * value - np.maximum(step, 0)
    raise AssertionError("Unresolved bounds")


def assess_soft(work, engine, pair):
    joint = [row[4] for row in pair]
    proj = [reconstruct(row[3], row[4])[0] for row in pair]
    results = []
    for budget in BUDGETS:
        def score(side, idx):
            guard(work)
            _, _, board, moves, _ = pair[side]
            board.push(moves[idx])
            try:
                return grade(engine, board, board.turn, budget) / 2000.
            finally:
                board.pop()
        outcome = certify(joint, proj, score)
        results.append(outcome)
        if not outcome["sign"]:
            break
    item = dict(i=pair[0][0], tests=results)
    if len(results) == 2 and results[0]["sign"] == results[1]["sign"]:
        item["unrestricted"] = [grade(engine, row[2], not row[2].turn, BUDGETS[1]) for row in pair]
    return item


def run(work):
    guard(work)
    data, _ = training_pairs(work)
    cache = work / "v64/repr"
    path = cache / "weighted"
    path.mkdir(exist_ok=True)
    save(path / "judge.json", dict(query=QUERY, soft=digest(cache / "soft.json"), engine=STOCKFISH,
                                    options=OPTIONS, budgets=list(BUDGETS), chess=chess.__version__,
                                    grade="last unbounded WDL", margin=MARGIN))
    total = 0
    with engine_for(work) as engine:
        for rows in chunks(cached(work, data), 2*BATCH):
            start = rows[0][0]
            dest = path / f"block-{start:04}.json"
            if dest.exists():
                continue
            results = []
            for i, pair in enumerate(chunks(rows, 2), start):
                if pair[0][0] != i or pair[1][0] != i:
                    raise ValueError("Different boards within a pair")
                item = assess_soft(work, engine, pair)
                total += sum(t["calls"] for t in item["tests"])
                results.append(item)
            guard(work)
            save(dest, results)
            if start % (16*BATCH) == 0:
                print(start+BATCH, "roots reached,", total, "queries this run", flush=True)


def verify_hits(work):
    """Independently replay every term of each positive screen, without pruning."""
    data, _ = training_pairs(work)
    path = work / "v64/repr/weighted"
    hits = {row["i"]:row for i in range(0, len(data["index"]), BATCH)
            for row in read(path / f"block-{i:04}.json") if row["tests"][0]["sign"]}
    evidence = {}
    with engine_for(work) as engine:
        for pair in chunks(cached(work, data), 2):
            i = pair[0][0]
            if i not in hits:
                continue
            scores = []
            for budget, test in zip(BUDGETS, hits[i]["tests"], strict=True):
                gaps = np.zeros(2)
                for k, (_, _, board, moves, p) in enumerate(pair):
                    q, _ = reconstruct(moves, p)
                    values = []
                    for move in moves:
                        guard(work)
                        board.push(move)
                        values.append(grade(engine, board, board.turn, budget) / 2000.)
                        board.pop()
                    gaps += (1 if k == 0 else -1) * np.array([p @ values, q @ values])
                check = np.array([*gaps, gaps[0]-gaps[1]])
                if (np.any(check < np.array(test["lower"]) - 1e-10)
                        or np.any(check > np.array(test["upper"]) + 1e-10)
                        or verdict(check, check, final=True) != test["sign"]):
                    raise ValueError("Exhaustive grade disagrees with the bounded screen")
                scores.append(gaps.tolist())
            evidence[str(i)] = scores
    if len(evidence) != len(hits):
        raise ValueError("Incomplete exhaustive checks")
    guard(work)
    save(path / "full.json", evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    work = parser.parse_args().work.resolve()
    run(work)
    verify_hits(work)
