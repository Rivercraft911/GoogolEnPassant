"""Would either teacher keep a win where a confirmed player dropped it?

This is an offline review of completed games. Never export the positions as training cases.
"""
import argparse
from collections import Counter
from pathlib import Path

import chess
import chess.syzygy
import numpy as np

from benchmarks.data.rev2_bt4 import ENCODING, EXPORTS, NETWORK, Teacher
from benchmarks.data.rev2_cache import check
from benchmarks.data.teacher_cache import compiled_teacher
from benchmarks.evaluation.rev2_guardrails import load_sources
from benchmarks.evaluation.rev2_matches import L1, digest, l1_long, read, save
from benchmarks.reporting.rev2_comparison import paired
from benchmarks.reporting.rev2_gate import contract_data
from benchmarks.reporting.rev2_lines import first_loss
from benchmarks.reporting.rev2_secondary import identities
from benchmarks.selfplay.rev2_pairs import inputs
from gep.board import legal_moves

BATCH = 32


def retains(board, move, table):
    """Keep immediate draw claims and checkmate. Syzygy WDL assumes a fresh clock thereafter."""
    if move not in board.legal_moves or move.promotion not in (None, chess.QUEEN):
        raise ValueError("Invalid move for a queen-only policy")
    color = board.turn
    board.push(move)
    try:
        end = board.outcome(claim_draw=True)
        if end:
            return end.winner == color
        return table.probe_wdl(board) == -2
    finally:
        board.pop()


def options(board, table):
    if board.outcome(claim_draw=True) or table.probe_wdl(board) != 2:
        raise ValueError("Expected a live winning position")
    return {move.uci(): retains(board, move, table) for _, move in legal_moves(board, False)}


def mistake(fen, row, table):
    event = first_loss(fen, row, table)
    if not event["player_move"]:
        return None
    board = chess.Board(fen)
    for uci in row["line"][:event["ply"] - 1]:
        board.push_uci(uci)
    return board, row["line"][event["ply"] - 1], event


def decisions(names, winning, probabilities):
    if len(names) != len(set(names)) or set(names) != set(winning) or not names:
        raise ValueError("Teacher and tablebase action sets differ")
    keep = np.array([winning[m] for m in names], dtype=bool)
    result = {}
    for key in ("l1", "bt4"):
        p = np.array(probabilities[key], dtype=np.float64)
        if p.shape != keep.shape or (p < 0).any() or not np.isclose(p.sum(), 1, atol=1e-6):
            raise ValueError("Invalid legal probabilities")
        best = names[int(p.argmax())]
        result[key] = dict(move=best, kept=bool(winning[best]), mass=float(p[keep].sum() / p.sum()))
    a, b = (result[k]["kept"] for k in ("l1", "bt4"))
    return dict(**result, legal=len(names), alternatives=int(keep.sum()),
                outcome=("both" if a and b else "l1_only" if a else "bt4_only" if b else "neither"))


def predict(boards, small, large):
    import mlx.core as mx
    data, rows = inputs(boards)
    args = [data[k] for k in ("x", "aux", "m")]
    valid = data["legal"]
    counts = valid.sum(1, dtype=np.int32)
    a = np.asarray(small(*(mx.array(x) for x in (*args, counts))))
    b = large(*args, valid)
    for probabilities in (a, b):
        if probabilities.shape != valid.shape or probabilities[~valid].any():
            raise ValueError("Nonzero padding or wrong policy shape")
    return [([move.uci() for _, move in row], dict(l1=a[i, :len(row)], bt4=b[i, :len(row)]))
            for i, row in enumerate(rows)]


def proportions(rows):
    if not rows:
        raise ValueError("No choices to score")
    n = len(rows)
    counts = Counter(item["outcome"] for item in rows)
    groups = {k: counts[k] for k in ("both", "l1_only", "bt4_only", "neither")}
    if sum(groups.values()) != n:
        raise ValueError("Incomplete action outcomes")
    return dict(cases=n, choices=groups,
                with_alternative=sum(row["alternatives"] > 0 for row in rows),
                forced=sum(row["legal"] == 1 for row in rows),
                mean_retained={k: float(np.mean([x[k]["mass"] for x in rows])) for k in ("l1", "bt4")},
                mean_uniform=float(np.mean([x["alternatives"] / x["legal"] for x in rows])))


def summarize(roots, slips, defender, expected):
    if len(roots) != 1024 or len(slips) + defender != expected:
        raise ValueError("Inconsistent numbers of winning starts or failed wins")
    initial = proportions(roots)
    l1, bt4 = (np.array([[row[k]["kept"] for row in roots]]) for k in ("l1", "bt4"))
    initial.update(bt4_vs_l1=paired(bt4, l1),
                   candidate_kept=[sum(row["actual"][i] for row in roots) for i in range(3)])
    return dict(initial=initial, missed=expected, defender_turn=defender, slips=proportions(slips),
                by_event={key: proportions([row for row in slips if row["event"] == key])
                          for key in sorted({row["event"] for row in slips})},
                by_seed={str(key): proportions([row for row in slips if row["seed"] == key])
                         for key in sorted({row["seed"] for row in slips})})


def review(work, contract, contract_sha256, grade, grade_sha256):
    import mlx.core as mx
    import onnxruntime as ort

    def guard():
        if (work/"v63/control/STOP").exists():
            raise InterruptedError("Stopped before the next batch")

    guard()
    mx.set_default_device(mx.cpu)
    spec = contract_data(contract, contract_sha256)
    g = read(check(grade, grade_sha256))
    size = g["size"]
    models = identities(spec, contract_sha256, g, size)["candidate"]
    load_sources(work)
    detail = {row["seed"]:row for row in g["inputs"] if row["arm"] == "candidate"}
    records = {}
    for model in models:
        seed = model["seed"]
        path = work/"v61/guards/confirm"/f"{size}-candidate-{seed}.json"
        raw = read(check(path, detail[seed]["report"]))
        if raw["weights_sha256"] != model["weights_sha256"]:
            raise ValueError("Changed endgame player")
        records[seed] = {k:r for k,r in raw["endgames"].items() if r["wdl"] == 2}
    seeds = spec["seeds"][size]
    starts = sorted(records[seeds[0]])
    if any(sorted(records[s]) != starts for s in seeds):
        raise ValueError("Different winning starts")
    converted = [sum(r["success"] for r in records[s].values()) for s in seeds]
    if converted != g["guardrails"]["wins"]["candidate_totals"]:
        raise ValueError("Different win counts")
    teacher = Teacher(work/"v63/bt4/bt4-f32.onnx")
    if EXPORTS[teacher.sha] != "f32":
        raise ValueError("Expected pinned FP32 BT4")
    small = compiled_teacher(l1_long(check(work/"v23/kilroy/weights.safetensors", L1), square_logits=True))
    roots, slips, jobs, defender = [], [], [], 0
    for fen in starts:
        actual = [records[s][fen]["line"][0] for s in seeds]
        jobs.append((chess.Board(fen), actual, None))
    with chess.syzygy.open_tablebase(str(work/"v46/tables")) as table:
        for seed in seeds:
            guard()
            for fen in starts:
                row = records[seed][fen]
                if row["success"]:
                    continue
                entry = mistake(fen, row, table)
                if entry is None:
                    defender += 1
                else:
                    board, played, event = entry
                    jobs.append((board, [played], dict(seed=seed, event=event["event"])))
        # Each failure counts once per fitted student, even when histories coincide.
        for i in range(0, len(jobs), BATCH):
            guard()
            batch = jobs[i:i+BATCH]
            scored = predict([b for b, _, _ in batch], small, teacher)
            for (b, actual, event), (uci, probabilities) in zip(batch, scored, strict=True):
                winning = options(b, table)
                item = decisions(uci, winning, probabilities)
                if event is None:
                    roots.append(dict(**item, actual=[winning[m] for m in actual]))
                elif winning[actual[0]]:
                    raise ValueError("Recorded error still preserves the win")
                else:
                    slips.append(dict(**item, **event))
            if i % (8*BATCH) == 0:
                print("Reviewed", i+len(batch), "of", len(jobs), flush=True)
    report = summarize(roots, slips, defender, 3*1024-sum(converted))
    check(grade, grade_sha256)
    return dict(size=size, contract=contract_sha256, grade=grade_sha256, seeds=seeds,
                l1=L1, bt4=NETWORK, export=teacher.sha, encoding=ENCODING, batch=BATCH,
                python_chess=chess.__version__, mlx=mx.__version__, onnxruntime=ort.__version__,
                method="Post hoc. Compare one greedy move at all won starts and on student errors. "
                       "Immediate claims use history. Other WDL assumes a fresh clock. "
                       "BT4 uses archive input. Retaining a win does not guarantee conversion.",
                **report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "contract", "grade", "out"):
        p.add_argument("--"+arg, type=Path, required=True)
    for arg in ("grade-sha256", "contract-sha256"):
        p.add_argument("--"+arg, required=True)
    args = vars(p.parse_args())
    out = args.pop("out")
    save(out, review(**args))


if __name__ == "__main__":
    main()
