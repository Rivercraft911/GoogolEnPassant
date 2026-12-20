"""Summarize the V25 reply projection, greedy decisions and bounded soft reversals."""

import argparse
from collections import Counter
from pathlib import Path

import chess
import numpy as np

from benchmarks.data.v64_repr import BATCH, QUERY, ROWS, SCORES, guard, training_pairs
from benchmarks.evaluation.rev2_matches import L1, digest, read, save
from benchmarks.evaluation.v64_repr import BUDGETS, OPTIONS, STOCKFISH, changed
from benchmarks.evaluation.v64_repr_soft import MARGIN, verdict


def profile(rows):
    tv = np.asarray([r["tv"] for r in rows])
    return dict(children=len(rows), crossed_legal=sum(r["crossed"] for r in rows),
                changed=sum(r["joint"] != r["projected"] for r in rows),
                changed_product=sum(r["joint"] != r["product"] for r in rows),
                mean_tv=float(tv.mean()), p95_tv=float(np.quantile(tv, .95)),
                mean_kl=float(np.mean([r["kl"] for r in rows])))


def top_counts(pair, results):
    """The lower root score is a stronger reply. The higher root score is a better proposal."""
    c = Counter(changed_roots=1)
    shallow, deep = [results[str(b)] for b in BUDGETS]
    for row, early, late in zip(pair, shallow, deep, strict=True):
        deltas = [r["projected"]-r["joint"] for r in (early, late)]
        if row["joint"] == row["projected"]:
            if any(deltas):
                raise ValueError("Different scores for one reply")
            continue
        c["changed_replies"] += 1
        c["reply_gap_05_deep"] += abs(deltas[1]) >= 100
        c["joint_reply_better_05_both"] += min(deltas) >= 100
        c["projected_reply_better_05_both"] += max(deltas) <= -100

    def gap(block, method):
        return block[0][method] - block[1][method]

    def flip(block):
        return gap(block, "joint") * gap(block, "projected") < 0

    if flip(deep):
        c["deep_reversals"] += 1
        c["repeated_reversals"] += flip(shallow) and gap(shallow, "joint") * gap(deep, "joint") > 0
        if abs(gap(deep, "unrestricted")) >= 100:
            winner = "joint" if gap(deep, "unrestricted") * gap(deep, "joint") > 0 else "projected"
            c[winner + "_root_better_05_deep"] += 1
    elif (gap(deep, "joint") == 0) != (gap(deep, "projected") == 0):
        c["deep_one_tie"] += 1
    return c


def soft_counts(item, tv):
    tests = item["tests"]
    first = tests[0]
    if (len(tests) != 1 + bool(first["sign"])
            or (tv < 2*MARGIN - 1e-10 and first["calls"] != 0)):
        raise ValueError("Inconsistent soft screen")
    for test in tests:
        lo, hi = test["lower"], test["upper"]
        if (not all(-2.000001 <= a <= b + 1e-12 <= 2.000001 for a, b in zip(lo, hi, strict=True))
                or verdict(lo, hi, final=lo == hi) != test["sign"]):
            raise ValueError("Uncertified reversal")
    c = Counter(roots=1, eliminated_by_tv=int(first["calls"] == 0),
                reply_queries=sum(t["calls"] for t in tests), first_reversals=int(bool(first["sign"])))
    ok = len(tests) == 2 and tests[1]["sign"] == first["sign"]
    if ok != ("unrestricted" in item):
        raise ValueError("Wrong unrestricted coverage")
    if ok:
        c["repeated_reversals"] += 1
        a, b = item["unrestricted"]
        c["unrestricted_gap_05"] += abs(a-b) >= 100
        c["unrestricted_abs_gap_units"] += abs(a-b)
    return c


def report(work):
    guard(work)
    path = work / "v64/repr"
    soft = read(path / "soft.json")
    source = read(path / "projection.json")
    if (soft["weights"] != L1 or soft["query"] != QUERY or source["scores"] != SCORES
            or soft["chess"] != chess.__version__ or soft["device"] != "cpu"
            or source["soft"] != digest(path / "soft.json") or source["query"] != QUERY):
        raise ValueError("Unexpected labels")
    rows = source["rows"]
    _, active = training_pairs(work)
    if [r["active"] for r in rows] != np.repeat(active, 2).tolist():
        raise ValueError("Mismatched active rows")
    common = dict(engine=STOCKFISH, options=OPTIONS, budgets=list(BUDGETS), chess=chess.__version__,
                  grade="last unbounded WDL")
    top = dict(**common, projection=digest(path / "projection.json"))
    weighted = dict(**common, query=QUERY, soft=source["soft"], margin=MARGIN)
    if read(path / "top/judge.json") != top or read(path / "weighted/judge.json") != weighted:
        raise ValueError("Unexpected grading protocol")
    greedy, soft_stats = Counter(), Counter()
    for i, pair, _ in changed(work):
        item = read(path / f"top/grade-{i:04}.json")
        if {k:v for k, v in item.items() if k != "results"} != dict(**top, i=i):
            raise ValueError("Incompatible top grades")
        greedy.update(top_counts(pair, item["results"]))
    exhaustive = read(path / "weighted/full.json")
    for lo in range(0, ROWS, BATCH):
        guard(work)
        records = read(path / f"weighted/block-{lo:04}.json")
        for i, item in zip(range(lo, lo+BATCH), records, strict=True):
            if item["i"] != i:
                raise ValueError("Soft grades for different roots")
            tv = rows[2*i]["tv"] + rows[2*i+1]["tv"]
            soft_stats.update(soft_counts(item, tv))
            if item["tests"][0]["sign"]:
                for (x, y), test in zip(exhaustive.pop(str(i)), item["tests"], strict=True):
                    point = [x, y, x-y]
                    if verdict(point, point, final=True) != test["sign"]:
                        raise ValueError("Exhaustive outcome changed")
                soft_stats["exhaustive_rechecks"] += 1
    totals = profile(rows)
    if exhaustive or greedy["changed_replies"] != totals["changed"] or soft_stats["roots"] != ROWS:
        raise ValueError("Incomplete verdicts")
    return dict(scope="V25 training pairs only. No fitting or matches.",
                query=QUERY, scores=SCORES, l1=L1, mlx=soft["mlx"], **common,
                score_units_per_point=2000, soft_margin=MARGIN,
                all=totals, active=profile([r for r in rows if r["active"]]),
                greedy=dict(greedy), soft=dict(soft_stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    work = parser.parse_args().work.resolve()
    result = report(work)
    save(work / "v64/repr/v64-repr-replies.json", result)
    print(result["greedy"], result["soft"])
