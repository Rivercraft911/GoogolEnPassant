"""Check coverage and aggregate Book's matched board states across draw histories."""

import argparse
from collections import Counter
from pathlib import Path

import chess

from benchmarks.data.rev2_cache import check
from benchmarks.data.v64_repr import guard
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.evaluation.v64_repr import BUDGETS, OPTIONS, STOCKFISH
from benchmarks.evaluation.v64_repr_history import (
    HIGH, MARGIN, RECHECK, REPEAT, SOURCE, decide, records, repeated,
)
from gep.board import legal_moves


def counts(row):
    c = Counter(repetitions=1)
    if row is None:
        return c
    c["same_decision"] = 1
    c["ended_after_book"] = int(len(row["suffix"]) == 1)
    played = row["suffix"][0]
    checks = row["checks"]
    screen = decide(checks[:1], played)
    if len(checks) != 1 + any(screen[k] for k in ("conflict", "high", "played_fell")):
        raise ValueError("Wrong deep coverage")
    c["legal_choices"] = len(checks[0])
    c["screen_conflict"] = int(screen["conflict"])
    c["screen_played_fell"] = int(screen["played_fell"])
    if c["ended_after_book"] and any(scores[played][1] != 1000 for scores in checks):
        raise ValueError("Automatic draw valued differently")
    if len(checks) == 1:
        return c
    c["regraded"] = 1
    c["deep_choices"] = len(checks[0])
    full = decide(checks, played)
    c["conflict_both"] = int(full["conflict"])
    c["played_fell_both"] = int(full["played_fell"])
    if ("no_stack" in row) != full["conflict"]:
        raise ValueError("Missing or unexpected clock control")
    if full["conflict"]:
        control = row["no_stack"]
        if len(control) != 2 or any(s.keys() != checks[0].keys() for s in control):
            raise ValueError("Different clock control")
        c["conflict_also_without_stack"] = int(decide(control, played)["conflict"])
    # Restrict to alternatives even if the judge valued the recorded move highly.
    high = [m for m in checks[0] if m != played and all(s[m][1] >= HIGH for s in checks)]
    c["strong_alternative_both"] = int(bool(high))
    good = [m for m in high if all(max(v[0] for v in s.values()) - s[m][0] < MARGIN for s in checks)]
    c["strong_also_good_early"] = int(bool(good))
    # Did the original move look bad on visit one, or did the two choices look alike?
    c["both_good_early"] = int(bool(good) and all(
        max(v[0] for v in s.values()) - s[played][0] < MARGIN for s in checks))
    c["strong_better_early_05"] = int(any(
        all(s[m][0] - s[played][0] >= MARGIN for s in checks) for m in good))
    c["strong_better_early_10"] = int(any(
        all(s[m][0] - s[played][0] >= 2*MARGIN for s in checks) for m in good))
    return c


def recheck_counts(row, extra):
    played = row["suffix"][0]
    history = decide([*row["checks"], extra["history"]], played)
    clean = decide([*row["no_stack"], extra["clean"]], played)
    return Counter(conflict_all_three=int(history["conflict"]),
                   still_conflict_without_stack=int(history["conflict"] and clean["conflict"]))


def report(work):
    guard(work)
    root = work / "v64/repr/history"
    protocol = dict(source=SOURCE, engine=STOCKFISH, options=OPTIONS, budgets=list(BUDGETS),
                    chess=chess.__version__, grade="last unbounded WDL", margin=MARGIN, high=HIGH)
    if read(root / "protocol.json") != protocol:
        raise ValueError("Different protocol")
    entries = read(root / "index.json")
    checkup = read(root / "recheck.json")
    if checkup["index"] != digest(root / "index.json") or checkup["nodes"] != RECHECK:
        raise ValueError("Different recheck")
    extra = checkup["results"]
    stamps = {v["name"]:v["sha256"] for v in entries}
    if len(stamps) != len(entries):
        raise ValueError("Repeated grade")
    totals, by_rival, unique = Counter(), {}, set()
    for rival, seed, games in records(work):
        group = Counter(games=len(games))
        for i, game in enumerate(games):
            if game["reason"] != REPEAT:
                continue
            guard(work)
            name = f"{rival}-{seed}-{i:03}.json"
            item = read(check(root / name, stamps.pop(name)))
            if (item["rival"], item["seed"], item["ordinal"]) != (rival, seed, i):
                raise ValueError("Wrong game")
            row, pair = item["result"], repeated(game)
            if (row is None) != (pair is None):
                raise ValueError("Different visits")
            if pair is not None:
                early, late, suffix = pair
                expected = {m.uci() for _, m in legal_moves(early, False)}
                if (len(early.move_stack) != row["early"] or len(late.move_stack) != row["late"]
                        or suffix != row["suffix"] or any(s.keys() != expected for s in row["checks"])):
                    raise ValueError("Unexpected decision, history or legal set")
                unique.add((game["candidate_white"], tuple(game["line"])))
            group.update(counts(row))
            if row and "no_stack" in row:
                group.update(recheck_counts(row, extra.pop(name)))
        totals.update(group)
        by_rival.setdefault(rival, Counter()).update(group)
    if stamps or extra or totals["games"] != 1920:
        raise ValueError("Unexpected grade coverage")
    return dict(scope="Exploratory. V63 development games only. Counts include repeated openings.",
                **protocol, recheck_nodes=RECHECK, score_units_per_point=2000,
                unique_matched_lines=len(unique),
                all=totals, by_rival=by_rival)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    work = parser.parse_args().work.resolve()
    result = report(work)
    save(work / "v64/repr/v64-repr-history.json", result)
    print(result["all"])
