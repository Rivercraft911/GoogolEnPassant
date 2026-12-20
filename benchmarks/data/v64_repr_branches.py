"""Freeze the first-visit moves for an offline diagnostic before playing any lines."""

import argparse
from collections import Counter
from pathlib import Path

from benchmarks.data.rev2_cache import check
from benchmarks.data.v64_repr import guard
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.evaluation.v64_repr_history import HIGH, MARGIN, SOURCE


INDEX = "3219e4f5fd0818c8818c8cceacc8abad73f2346713e2b1e7a698f86450f83fd5"
PLAN = Path(__file__).resolve().parents[1] / "results/v64-repr-branch-plan.json"
ARMS = ("original", "targeted", "matched")


def select(row):
    if not row or len(row["checks"]) != 2:
        return None
    original = row["suffix"][0]
    checks = row["checks"]
    if checks[0].keys() != checks[1].keys() or original not in checks[0]:
        raise ValueError("Different move sets")
    best = [max(v[0] for v in s.values()) for s in checks]
    eligible = [m for m in checks[0] if all(x - s[m][0] < MARGIN for x, s in zip(best, checks))]
    if original not in eligible or len(eligible) < 3:
        return None
    eligible.remove(original)

    def order(m):
        late = [s[m][1] for s in checks]
        return -min(late), -sum(late), m

    targeted = min(eligible, key=order)
    if min(s[targeted][1] for s in checks) < HIGH:
        return None
    eligible.remove(targeted)

    def distance(m):
        gaps = [abs(s[m][0] - s[targeted][0]) for s in checks]
        return max(gaps), sum(gaps), m

    matched = min(eligible, key=distance)
    return dict(moves=dict(original=original, targeted=targeted, matched=matched),
                matched_high=min(s[matched][1] for s in checks) >= HIGH,
                early_gap=distance(matched)[0])


def prepare(work):
    guard(work)
    root = work / "v64/repr"
    history = root / "history"
    path = root / "branches"
    path.mkdir(exist_ok=True)
    rows = []
    for entry in read(check(history / "index.json", INDEX)):
        guard(work)
        item = read(check(history / entry["name"], entry["sha256"]))
        row = item["result"]
        selection = select(row)
        if selection:
            rows.append(dict(rival=item["rival"], seed=item["seed"], ordinal=item["ordinal"],
                             ply=row["early"], **selection))
    if not rows or len({(r["rival"], r["seed"], r["ordinal"]) for r in rows}) != len(rows):
        raise ValueError("No selections or duplicate decisions")
    save(path / "selection.json", rows)
    stamp = dict(source=SOURCE, index=INDEX, selection=digest(path / "selection.json"),
                 decisions=len(rows), by_opponent=Counter(r["rival"] for r in rows),
                 control_also_high=sum(r["matched_high"] for r in rows),
                 arms=list(ARMS), cap_after_opening=320, bootstrap_seed=9396148, resamples=20_000,
                 scope="V63 development repetitions only. Never use the cases for training.",
                 first="Each move within 0.05 of best on both first-visit grades, strictly.",
                 targeted="Exclude original. Maximize minimum later grade, then sum, then first UCI. "
                          "Require both later grades >=0.80.",
                 matched="Exclude original and targeted. Minimize maximum absolute first-visit "
                         "grade gap to targeted, then sum, then first UCI. Ignore later grades.",
                 play="Force each move on visit one. Resume frozen greedy Book and original opponent. "
                      "Claim draws immediately. Reproduce original line exactly.",
                 primary="Mean paired targeted minus matched game points. Resample four-ply "
                         "opening families with all seeds, rivals and colors together. "
                         "Unfinished games contribute lower and upper score bounds.")
    save(path / PLAN.name, stamp)
    return stamp


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    print(prepare(parser.parse_args().work.resolve()))
