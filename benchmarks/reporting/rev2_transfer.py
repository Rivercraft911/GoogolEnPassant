"""Combine the two Blunder teacher pairs and development-only checks."""

import argparse
from pathlib import Path

from benchmarks.evaluation.rev2_league import roster, opening_book
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting.rev2_selection import add_matches, assemble, metric, panels


ARMS = ["l1_student", "bt4"]
SEEDS = [6341, 6342]
DIRECT = "bt4-vs-l1_student"


def student_grades(folder, players, mark):
    path = folder / f"summary-l1_student-bt4-6341-6342-{mark}m.json"
    grades = read(path)
    if (grades["seeds"] != SEEDS or grades["games"]["all"] != 2048 or grades["positions"] != mark * 1_000_000
            or set(grades["students"]) != set(ARMS)):
        raise ValueError("Wrong Stockfish panel")
    for arm in ARMS:
        for seed in SEEDS:
            result = folder / f"{arm}-{seed}-{mark}m.json"
            row = read(result)
            weights = players[arm][seed]
            if (digest(result) != grades["files"][result.name] or row["input"] != grades["input"]
                    or row["metadata"] != digest(weights.with_suffix(".json"))
                    or row["weights"] != digest(weights) or len(row["moves"]) != 2048):
                raise ValueError("Student or board mismatch")
    return dict(receipt=digest(path), panel=grades["input"], games=grades["games"],
                choices={arm: grades["students"][arm]["choices"] for arm in ARMS},
                by_teacher=grades["by_teacher"],
                delta=grades["bt4_minus_l1_student"])


def transfer(work):
    root = work / "v63"
    league = root / "league"
    extra = league / "blunder-teacher-extra"
    plan = root / "plans/blunder-teacher-arms.json"
    report = assemble(work, plan, ARMS[0], extra, "extra", ["primary", "pawn"])
    players, _, seeds = roster(read(plan), ARMS[0])
    if seeds != SEEDS or set(players) != set(ARMS):
        raise ValueError("Wrong teacher study")
    report["panels"] = panels(root / "dev-results/blunder-teacher", players["bt4"], players["l1_student"], seeds)
    screen = add_matches(work, report, league / "blunder-teacher-screen", "screen", ["stockfish"])
    request = read(league / "blunder-teacher-screen/request.json")
    study = root / "studies/blunder-teacher"
    scores = read(study / "scores.json")
    for a, b in read(study / "request.json")["pairs"]:
        name = f"{a}-vs-{b}"
        data = scores[name]
        if a == "bt4" and b in ("l1", "pawn"):
            data["gain_vs_control"] = scores[f"change_vs_{b}"]
        item = metric(study, name, data, request)
        if item["games"] != 384:
            raise ValueError("Incomplete screen")
        screen["scores"][name] = item
    if len(screen["scores"]) != 7:
        raise ValueError("Expected seven matchups")
    report["screen"] = screen
    curves = report["learning"] = {}
    _, opening_id, _ = opening_book(work, "screen")
    for mark in (1, 3, 5):
        selected = players
        result = screen["scores"][DIRECT]
        if mark != 5:
            folder = league / f"blunder-teacher-{mark}m-screen"
            request = read(folder / "request.json")
            partial = {arm: [str(weights[seed].parent / f"at-{mark}000000") for seed in seeds]
                       for arm, weights in players.items()}
            selected, ids, _ = roster(partial, "l1_student")
            if (request["seeds"] != seeds or request["models"] != ids
                    or request["openings_sha256"] != opening_id):
                raise ValueError("Unmatched snapshot inputs")
            result = metric(folder, DIRECT, read(folder / "primary.json")["scores"][DIRECT], request)
        curves[str(mark)] = dict(direct=result, stockfish4096=student_grades(root / "student-transfer",
                                                                           selected, mark))
    if len({v["stockfish4096"]["panel"] for v in curves.values()}) != 1:
        raise ValueError("Different teacher panels")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    save(args.out, transfer(args.work.resolve()))
