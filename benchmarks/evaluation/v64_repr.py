"""Diagnostic only. How much does a legal, additive reply distribution lose?

Use L1-long's exact source and destination marginals. Reconstruct the
maximum-entropy joint on the legal mask, and examine only changed choices.
"""

import argparse
from pathlib import Path

import chess
import chess.engine
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_suites import STOCKFISH
from benchmarks.data.v64_repr import QUERY, SCORES, cached, child, guard, training_pairs
from benchmarks.evaluation.rev2_matches import digest, read, save


OPTIONS = {"Threads": 1, "Hash": 1, "UCI_ShowWDL": True, "SyzygyProbeLimit": 0,
           "UCI_LimitStrength": False, "Skill Level": 20}
BUDGETS = (4096, 16384)
ENGINE = "v18/teacher/stockfish/stockfish-macos-universal"


def engine_for(work):
    guard(work)
    engine = chess.engine.SimpleEngine.popen_uci(str(check(work / ENGINE, STOCKFISH)))
    try:
        if engine.id["name"] != "Stockfish 19":
            raise ValueError("Unexpected engine")
        engine.configure(OPTIONS)
        return engine
    except BaseException:
        engine.quit()
        raise


def grade(engine, board, side, nodes):
    """Use the last complete, unbounded WDL update with an independent fresh hash."""
    outcome = board.outcome(claim_draw=True)
    if outcome:
        return 1000 if outcome.winner is None else 2000 * int(outcome.winner == side)
    info = None
    with engine.analysis(board, chess.engine.Limit(nodes=nodes), game=object()) as stream:
        for line in stream:
            if (line.get("pv") and line.get("wdl") is not None
                    and not line.get("lowerbound") and not line.get("upperbound")):
                info = line
    if not info or not board.is_legal(info["pv"][0]):
        raise ValueError("Missing complete legal best move")
    wdl = info["wdl"].pov(side)
    if wdl.total() != 1000:
        raise ValueError("Unexpected WDL scale")
    return 2 * wdl.wins + wdl.draws


def max_entropy(mask, rows, cols):
    """Legal additive-logit projection from just the two marginals.

    Column totals are held exact. Optimize the source log multipliers of
    p[i,j] = cols[j] * softmax_i(z[i], mask[:,j]). Its log is additive on
    legal edges. Tiny diagonal damping handles disconnected support.
    """
    if (mask.dtype != bool or mask.shape != (len(rows), len(cols))
            or not mask.any(1).all() or not mask.any(0).all()
            or not np.all(rows > 0) or not np.all(cols > 0)
            or abs(rows.sum() - 1) > 1e-12 or abs(cols.sum() - 1) > 1e-12):
        raise ValueError("Expected positive, normalized marginals on active endpoints")

    def evaluate(z):
        logits = np.where(mask, z[:, None], -np.inf)
        high = logits.max(axis=0)
        mass = np.exp(logits - high)
        norm = mass.sum(axis=0)
        loss = (high + np.log(norm)) @ cols - z @ rows
        return loss, mass / norm

    theta = np.log(rows)
    loss, soft = evaluate(theta)
    eye = np.eye(len(rows))
    for _ in range(200):
        p = soft * cols
        r = p.sum(1)
        g = r - rows
        if np.abs(g).sum() < 1e-10:
            return p
        h = np.diag(r) - np.einsum("ij,kj->ik", p, soft)
        # Keep a low-mass, nearly disconnected edge from dominating the step.
        damping = max(1e-13, float(np.abs(g).max()) / 8.)
        step = np.linalg.solve(h + damping * eye, g)
        size = 1.
        for _ in range(30):
            trial = theta - size * step
            candidate, update = evaluate(trial)
            if candidate <= loss - 1e-4 * size * (g @ step) + 1e-14:
                theta, loss, soft = trial, candidate, update
                break
            size *= .5
        else:
            break
    raise ArithmeticError("Failed to recover both marginals")


def reconstruct(moves, joint):
    """Preserve legal move order. Also return the naive masked product as a control."""
    if len(moves) != len(joint) or not np.isfinite(joint).all() or not np.all(joint > 0):
        raise ValueError("Need a positive finite target on each legal move")
    _, src = np.unique([m.from_square for m in moves], return_inverse=True)
    _, dst = np.unique([m.to_square for m in moves], return_inverse=True)
    rows, cols = np.bincount(src, weights=joint), np.bincount(dst, weights=joint)
    mask = np.zeros((len(rows), len(cols)), dtype=bool)
    mask[src, dst] = True
    if mask.sum() != len(moves):
        raise ValueError("Duplicate endpoints, possibly an underpromotion")
    product = rows[src] * cols[dst]
    projected = max_entropy(mask, rows, cols)
    return projected[src, dst], product / product.sum()


def crossed(board, x, y):
    """Can the endpoints of two replies also form two different legal replies?"""
    if not board.is_legal(x) or not board.is_legal(y) or x == y or x.promotion or y.promotion:
        raise ValueError("Expected distinct legal V25 replies without promotions")
    if x.from_square == y.from_square or x.to_square == y.to_square:
        return False
    return (board.is_legal(chess.Move(x.from_square, y.to_square))
            and board.is_legal(chess.Move(y.from_square, x.to_square)))


def projection(work):
    data, active = training_pairs(work)
    result = []
    for i, item, board, legal, p in cached(work, data):
        q, product = reconstruct(legal, p)
        result.append(dict(i=i, active=bool(active[i]), group=int(data["group"][i]),
                           crossed=crossed(board, board.parse_uci(item["x"]), board.parse_uci(item["y"])),
                           joint=legal[p.argmax()].uci(), projected=legal[q.argmax()].uci(),
                           product=legal[product.argmax()].uci(), tv=float(abs(p-q).sum() / 2),
                           kl=float(p @ (np.log(p) - np.log(q)))))
    guard(work)
    path = work / "v64/repr"
    save(path / "projection.json", dict(soft=digest(path / "soft.json"), query=QUERY,
                                        scores=SCORES, rows=result))
    return result


def changed(work):
    path = work / "v64/repr"
    data, _ = training_pairs(work)
    report = read(path / "projection.json")
    if (report["soft"], report["query"], report["scores"]) != (digest(path / "soft.json"), QUERY, SCORES):
        raise ValueError("Wrong label inputs")
    rows = report["rows"]
    if len(rows) != 2 * len(data["index"]):
        raise ValueError("Incomplete reply choices")
    for i in range(len(data["index"])):
        pair = rows[2*i:2*i+2]
        if not all(r["i"] == i for r in pair):
            raise ValueError("Misaligned child records")
        if any(r["joint"] != r["projected"] for r in pair):
            item = {k: str(data[k][i]) for k in ("fen", "a", "b")}
            yield i, pair, [child(item, key) for key in ("a", "b")]


def assess(engine, boards, pair, budget):
    """Use sorted unique replies and the same independent search budget per action."""
    result = []
    for board, row in zip(boards, pair, strict=True):
        side = not board.turn
        scores = {}
        for uci in sorted({row["joint"], row["projected"]}):
            board.push_uci(uci)
            scores[uci] = grade(engine, board, side, budget)
            board.pop()
        result.append(dict(joint=scores[row["joint"]], projected=scores[row["projected"]],
                           unrestricted=grade(engine, board, side, budget)))
    return result


def compare(work):
    guard(work)
    path = work / "v64/repr"
    meta = dict(projection=digest(path / "projection.json"), engine=STOCKFISH, options=OPTIONS,
                budgets=list(BUDGETS), chess=chess.__version__, grade="last unbounded WDL")
    path = path / "top"
    path.mkdir(exist_ok=True)
    save(path / "judge.json", meta)
    with engine_for(work) as engine:
        for n, (i, pair, boards) in enumerate(changed(work), 1):
            guard(work)
            dest = path / f"grade-{i:04}.json"
            if not dest.exists():
                results = {str(b): assess(engine, boards, pair, b) for b in BUDGETS}
                save(dest, dict(**meta, i=i, results=results))
            if not n % 100:
                print(n, "changed roots", flush=True)
    guard(work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    rows = projection(work)
    print("Changed replies", sum(r["joint"] != r["projected"] for r in rows), "of", len(rows), flush=True)
    compare(work)
