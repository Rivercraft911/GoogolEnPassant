"""Verify the teacher decision and rejudge every disagreement at higher depth."""

import argparse
from pathlib import Path

import chess
import chess.engine

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.evaluation.rev2_teacher import (
    BLOCK, BUDGET, ENCODING, L1, NETWORK, OPTIONS, PANEL, PER_GROUP, STOCKFISH, summarize,
)


GATE = "75b98d949022bed9c466b42fb7c9deb4dd1946403cf8e4e2539279bed9eb7089"
NODES = 4 * BUDGET


def validate(root):
    """Never accept a bare flag or a summary without the 64 committed input hashes."""
    folder = root / "gate"
    report = read(check(folder / "results.json", GATE))
    spec = read(check(folder / "input.json", report["input"]))
    panel = read(check(root / "panel/panel.json", PANEL))
    expected = dict(panel=PANEL, network=NETWORK, encoding=ENCODING, l1=L1,
                    judge=STOCKFISH, options=OPTIONS, nodes=BUDGET, block=BLOCK)
    if (any(spec[k] != v for k, v in expected.items()) or panel["train_hits"]
            or len(panel["rows"]) != 2 * PER_GROUP):
        raise ValueError("Wrong teacher check")
    records = []
    for start in range(0, 2 * PER_GROUP, BLOCK):
        name = f"block-{start:04d}.json"
        part = read(check(folder / name, report["files"][name]))
        if part["input"] != report["input"] or part["start"] != start or len(part["results"]) != BLOCK:
            raise ValueError("Teacher block mismatch")
        records.extend(part["results"])
    if any((r["game"], r["late"]) != (p["game"], p["late"])
           for r, p in zip(records, panel["rows"], strict=True)):
        raise ValueError("Different games or grouping")
    summary = summarize(records)
    if not summary["advance"] or any(report[k] != v for k, v in summary.items()):
        raise ValueError("Unconfirmed teacher result")
    return panel["rows"], records


def rescore(engine, line, record):
    """Equal moves contribute exactly zero at every depth. Recompute all distinct choices."""
    choices = sorted(set(record["moves"].values()))
    if len(choices) == 1:
        return record
    board = chess.Board()
    for move in line:
        board.push_uci(move)
    grade = {}
    for move in choices:
        board.push_uci(move)
        outcome = board.outcome(claim_draw=True)
        if outcome:
            points = .5 if outcome.winner is None else float(outcome.winner != board.turn)
            grade[move] = dict(points=points, nodes=0, reason=outcome.termination.name)
        else:
            info = engine.analyse(board, chess.engine.Limit(nodes=NODES), game=object())
            wdl = info["wdl"].relative
            # Use the child's losses, independently of the primary grader's pov conversion.
            grade[move] = dict(points=(wdl.losses + .5 * wdl.draws) / wdl.total(),
                               nodes=info["nodes"], depth=info["depth"])
        board.pop()
    return dict(record, grade=grade)


def audit(work):
    root = work / "v63"
    panel, records = validate(root)
    engine = check(work / "v18/teacher/stockfish/stockfish-macos-universal", STOCKFISH)
    out = root / "sensitivity"
    out.mkdir(exist_ok=True)
    spec = dict(primary=GATE, nodes=NODES, judge=STOCKFISH, options=OPTIONS,
                script=digest(Path(__file__)), chess=chess.__version__)
    save(out / "input.json", spec)
    stamp = digest(out / "input.json")
    rows, files = [], {}
    with chess.engine.SimpleEngine.popen_uci(str(engine.resolve())) as player:
        player.configure(OPTIONS)
        for i in range(0, len(records), BLOCK):
            if (root / "control/STOP").exists() or (out / "STOP").exists():
                raise InterruptedError("Teacher recheck stopped")
            path = out / f"block-{i:04d}.json"
            group = records[i:i + BLOCK]
            if not path.exists():
                results = [rescore(player, panel[i+j]["line"], row) for j, row in enumerate(group)]
                save(path, dict(input=stamp, start=i, results=results))
            chunk = read(path)
            if (chunk["input"] != stamp or chunk["start"] != i or any(
                    any(new[k] != old[k] for k in ("game", "moves", "late"))
                    for new, old in zip(chunk["results"], group, strict=True))):
                raise ValueError("Regraded samples changed")
            rows.extend(chunk["results"])
            files[path.name] = digest(path)
            print(len(rows), "checked", flush=True)
    scores = summarize(rows)
    scores.pop("advance")  # Sensitivity analysis never overrides the original gate.
    save(out / "results.json", dict(input=stamp, files=files, **scores))
    print(scores, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    audit(parser.parse_args().work)
