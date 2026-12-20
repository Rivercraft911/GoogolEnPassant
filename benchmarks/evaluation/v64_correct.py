"""Rescore fixed choices at two node budgets in fresh, single-threaded Stockfish games."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import chess
import chess.engine
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_suites import STOCKFISH
from benchmarks.data.v64_correct import BASE, cpu, guard, load, root
from benchmarks.evaluation.rev2_matches import digest, read, save


BUDGETS = (4096, 16_384)
OPTIONS = {"Threads": 1, "Hash": 1, "UCI_ShowWDL": True, "SyzygyProbeLimit": 0,
           "Skill Level": 20, "UCI_LimitStrength": False}
BLOCK = 64


def grade_child(engine, board, move, budget):
    child = board.copy()
    if move not in child.legal_moves:
        raise ValueError("Grading an illegal move")
    child.push(move)
    end = child.outcome(claim_draw=True)
    if end is not None:
        points = .5 if end.winner is None else float(end.winner == board.turn)
        return dict(points=points, nodes=0, reason=end.termination.name)
    answer = None
    with engine.analysis(child, chess.engine.Limit(nodes=budget), game=object()) as search:
        for info in search:
            if (info.get("pv") and "wdl" in info and not info.get("lowerbound")
                    and not info.get("upperbound")):
                answer = info
    if answer is None:
        raise ValueError("No unbounded engine answer")
    wdl = answer["wdl"].pov(board.turn)
    return dict(points=wdl.expectation(), nodes=answer["nodes"], depth=answer["depth"],
                wins=wdl.wins, draws=wdl.draws, losses=wdl.losses)


def from_slot(data, i, slot, board):
    if slot < 0 or not data["legal"][i, slot]:
        raise ValueError("Missing or illegal policy choice")
    src, dst = map(int, data["m"][i, slot])
    return board.find_move(src, dst)


def evaluate(engine, data, i, slots, propose, budgets):
    from benchmarks.reporting.rev2_scale_labels import rebuild

    board = rebuild(data["x"][i], data["aux"][i])
    choices = {name: from_slot(data, i, int(seq[i]), board).uci() for name, seq in slots.items()}
    if propose:
        suggestion = engine.play(board, chess.engine.Limit(nodes=4096), game=object()).move
        choices["proposal"] = suggestion.uci()
    grades = {uci: [grade_child(engine, board, chess.Move.from_uci(uci), budget)
                    for budget in budgets] for uci in sorted(set(choices.values()))}
    return dict(index=i, row=int(data["source_row"][i]), choices=choices, grades=grades)


def engine_path(work):
    return check(work/"v18/teacher/stockfish/stockfish-macos-universal", STOCKFISH)


def blocks(out, stamp, ids):
    rows, files = [], {}
    for k in range(0, len(ids), BLOCK):
        path = out/f"block-{k:05d}.json"
        group = read(path)
        indices = [r["index"] for r in group["rows"]]
        if group["input"] != stamp or indices != ids[k:k+BLOCK]:
            raise ValueError("Input or evaluation order changed")
        rows.extend(group["rows"])
        files[path.name] = digest(path)
    return rows, files


def run_grades(work, out, records, data, slots, ids, *, budgets=BUDGETS, workers=2, propose=False,
               stop=None):
    if workers not in (1, 2) or not ids or ids != sorted(set(ids)):
        raise ValueError("Use at most two workers and unique sample rows")

    def check_stop():
        guard(work)
        if stop is not None:
            stop()

    check_stop()
    engine = engine_path(work)
    out.mkdir(parents=True, exist_ok=True)
    save(out/"input.json", dict(**records, ids=ids, judge=STOCKFISH, options=OPTIONS,
                               budgets=list(budgets), block=BLOCK, proposal=propose,
                               python_chess=chess.__version__, slots=list(slots)))
    stamp = digest(out/"input.json")
    start = monotonic()

    def lane(worker):
        with chess.engine.SimpleEngine.popen_uci(str(engine.resolve())) as player:
            player.configure(OPTIONS)
            for k in range(worker*BLOCK, len(ids), workers*BLOCK):
                check_stop()
                path = out/f"block-{k:05d}.json"
                if path.exists():
                    continue
                rows = []
                for i in ids[k:k+BLOCK]:
                    check_stop()
                    rows.append(evaluate(player, data, i, slots,
                                         propose and data["uniform"][i], budgets))
                save(path, dict(input=stamp, rows=rows))
                if k % (BLOCK*8) == 0:
                    print(out.name, "starting row", k, "of", len(ids),
                          round(monotonic()-start, 1), "seconds", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lane, range(workers)))
    check_stop()
    result, files = blocks(out, stamp, ids)
    save(out/"verified.json", dict(input=stamp, files=files, rows=len(result)))
    return result


def verified(out):
    spec = read(out/"input.json")
    stamp = digest(out/"input.json")
    rows, files = blocks(out, stamp, spec["ids"])
    if read(out/"verified.json") != dict(input=stamp, files=files, rows=len(rows)):
        raise ValueError("Incomplete or modified grades")
    if spec["options"] != OPTIONS or spec["judge"] != STOCKFISH:
        raise ValueError("Different judge")
    return spec, rows


def judge(work, shard, workers):
    path = root(work)/f"samples/{shard:03d}.npz"
    data = load(path)
    if read(path.with_suffix(".json"))["parent"] != BASE:
        raise ValueError("Wrong parent")
    slots = dict(teacher=data["teacher"].argmax(1), archive=data["score"].argmax(1),
                 book=data["book"])
    if shard == 0:
        ids = list(range(len(data["x"])))
    else:
        shared = slots["teacher"] == slots["book"]
        ids = np.flatnonzero(data["persistent"] & ~data["seen"] & shared).tolist()
    out = root(work)/f"grades/{shard:03d}"
    spec = dict(shard=shard, sample=digest(path), parent=BASE)
    rows = run_grades(work, out, spec, data, slots, ids, workers=workers, propose=(shard == 0))
    print("Graded", len(rows), "positions for block", shard, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--shards", type=int, nargs="+", required=True)
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = p.parse_args()
    cpu()
    for shard in args.shards:
        judge(args.work, shard, args.workers)


if __name__ == "__main__":
    main()
