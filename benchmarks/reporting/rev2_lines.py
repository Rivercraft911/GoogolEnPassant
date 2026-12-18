"""Describe long puzzle lines and failed wins after the independent grade is fixed.

These splits are exploratory. Only the recorded guardrails affect qualification.
"""
import argparse
from collections import Counter
from pathlib import Path

import chess
import chess.syzygy
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_guardrails import load_sources
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting.rev2_comparison import paired
from benchmarks.reporting.rev2_gate import contract_data
from benchmarks.reporting.rev2_secondary import identities


def by_length(panels):
    """Group puzzles by required player decisions, without dropping failed first moves."""
    base = panels["archive"][0]
    groups = {k: [] for k in ("two", "three", "four_plus")}
    for key in sorted(base):
        length = len(base[key]["correct"])
        if length < 2:
            raise ValueError("Expected a multistep line")
        groups["two" if length == 2 else "three" if length == 3 else "four_plus"].append(key)
    result = {}
    for group, ids in groups.items():
        if not ids:
            continue
        summary = {}
        success = {}
        for arm, runs in panels.items():
            for run in runs:
                if (run.keys() != base.keys() or any(len(run[k]["correct"]) != len(base[k]["correct"])
                                                     for k in ids)):
                    raise ValueError("Different puzzle lines")
            first = np.array([[run[k]["first"] for k in ids] for run in runs], dtype=bool)
            solved = np.array([[run[k]["solved"] for k in ids] for run in runs], dtype=bool)
            if (solved & ~first).any():
                raise ValueError("Solved case has incorrect first move")
            success[arm] = solved
            summary[arm] = dict(first=first.mean(1).tolist(), complete=solved.mean(1).tolist(),
                                missed_first=int((~first).sum()), missed_later=int((first & ~solved).sum()),
                                solved=int(solved.sum()))
        result[group] = dict(paired=paired(success["candidate"], success["archive"]), counts=summary)
    return result


def first_loss(fen, record, table):
    """Find the first loss of an unconditional win, or a draw claim with the win still intact."""
    board = chess.Board(fen)
    if table.probe_wdl(board) != 2 or record["wdl"] != 2 or record["success"]:
        raise ValueError("Expected an unconverted win")
    promoted = False
    for ply, uci in enumerate(record["line"], 1):
        move = board.push_uci(uci)
        if not move:
            raise ValueError("Null move")
        phase = "after" if promoted else "promoting" if move.promotion else "before"
        promoted |= bool(move.promotion)
        final = ply == len(record["line"])
        end = board.outcome(claim_draw=final)
        if end:
            if not final or end.termination.name != record["reason"]:
                raise ValueError("Different end of game")
            event = end.termination.name.lower()
        else:
            relative = table.probe_wdl(board) * (-1 if ply % 2 else 1)
            if relative == 2:
                continue
            if ply % 2 == 0:
                raise ValueError("An opponent move cannot forfeit the player's forced win")
            event = "loss" if relative == -2 else "draw"
        return dict(phase=phase, event=event, ply=ply, player_move=bool(ply % 2))
    raise ValueError("A recorded failed win never lost its advantage")


def endings(panels, table):
    groups = {}
    base = panels["archive"][0]
    for key in sorted(base):
        entry = base[key]
        if entry["wdl"] == 2:
            groups.setdefault(entry["kind"], []).append(key)
    results = {}
    for group, keys in groups.items():
        stats, outcomes = {}, {}
        for arm, runs in panels.items():
            reasons, stages, failed_at, terminations = Counter(), Counter(), [], Counter()
            if any(run.keys() != base.keys() for run in runs):
                raise ValueError("Different endgame starts")
            for run in runs:
                for key in keys:
                    row = run[key]
                    if (row["kind"], row["wdl"]) != (group, 2):
                        raise ValueError("Changed material group or initial outcome")
                    if not row["success"]:
                        item = first_loss(key, row, table)
                        reasons[item["event"]] += 1
                        stages[item["phase"]] += 1
                        terminations[row["reason"].lower()] += 1
                        failed_at.append(item["ply"])
            choices = np.array([[run[k]["success"] for k in keys] for run in runs])
            outcomes[arm] = choices
            stats[arm] = dict(converted=choices.sum(1).tolist(), failures=len(failed_at),
                              first_event=dict(reasons), first_event_vs_promotion=dict(stages),
                              median_first_ply=float(np.median(failed_at)) if failed_at else None,
                              termination=dict(terminations))
        results[group] = dict(paired=paired(outcomes["candidate"], outcomes["archive"]), counts=stats)
    return results


def report(work, contract, contract_sha256, grade, grade_sha256):
    spec = contract_data(contract, contract_sha256)
    g = read(check(grade, grade_sha256))
    size = g["size"]
    ids = identities(spec, contract_sha256, g, size)
    # The grade replayed these exact reports. Recheck every digest and table file.
    load_sources(work)
    guards = {a: [] for a in ("candidate", "archive")}
    files = {(r["arm"], r["seed"]): r for r in g["inputs"]}
    for arm, runs in guards.items():
        for model in ids[arm]:
            seed = model["seed"]
            name = f"{size}-{arm}-{seed}.json"
            path = work / "v61/guards/confirm" / name
            data = read(check(path, files[arm, seed]["report"]))
            if data["weights_sha256"] != model["weights_sha256"]:
                raise ValueError("Wrong player in guardrail record")
            runs.append(data)

    def parts(field):
        return {arm: [run[field] for run in runs] for arm, runs in guards.items()}

    puzzles = by_length(parts("puzzles"))
    with chess.syzygy.open_tablebase(str(work / "v46/tables")) as table:
        wins = endings(parts("endgames"), table)
    for groups, metric in ((puzzles, "puzzles"), (wins, "wins")):
        for arm in guards:
            key = "candidate_totals" if arm == "candidate" else "reference_totals"
            total = sum(g["guardrails"][metric][key])
            count = sum(v["counts"][arm]["solved"] if metric == "puzzles"
                        else sum(v["counts"][arm]["converted"]) for v in groups.values())
            if count != total:
                raise ValueError("Results do not reconcile with the primary grade")
    check(grade, grade_sha256)
    return dict(size=size, grade=grade_sha256, contract=contract_sha256, seeds=spec["seeds"][size],
                method="Descriptive only. Count each puzzle once per seed. Resample cases with seeds together. "
                       "Group missed wins by the first theoretical drop or terminal draw, relative to the first "
                       "promotion by either side. Table values ignore prior reversible plies.",
                puzzles=puzzles, wins=wins)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "contract", "grade", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--contract-sha256", required=True)
    p.add_argument("--grade-sha256", required=True)
    args = vars(p.parse_args())
    dest = args.pop("out")
    result = report(**args)
    save(dest, result)
    print(result["size"], dest.name, digest(dest), flush=True)


if __name__ == "__main__":
    main()
