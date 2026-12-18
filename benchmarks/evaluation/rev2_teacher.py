"""Compare two raw BT4 policies with L1-long on one decision per fresh game."""

import argparse
from pathlib import Path

import chess
import chess.engine
import numpy as np

from benchmarks.data.rev2_bt4 import Teacher, ENCODING, NETWORK, EXPORTS
from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_suites import STOCKFISH
from benchmarks.data.rev2_teacher_panel import PER_GROUP, SEED, select
from benchmarks.evaluation.rev2_matches import L1, digest, l1_long, read, save
from benchmarks.reporting.rev2_pairs import bootstrap
from benchmarks.selfplay.rev2_pairs import inputs


BUDGET = 4096
BLOCK = 32
PANEL = "734a0985119bd611d93206df64d47200c2bc2a0e64b0266f9c98301fc109411f"
OPTIONS = {"Threads": 1, "Hash": 1, "UCI_ShowWDL": True, "SyzygyProbeLimit": 0, "Skill Level": 20,
           "UCI_LimitStrength": False}


def evaluate(engine, board, uci):
    """Judge each distinct child with fresh search state and the real game history."""
    child = board.copy()
    if not child.push_uci(uci):
        raise ValueError("Null move")
    end = child.outcome(claim_draw=True)
    if end:
        return dict(points=.5 if end.winner is None else float(end.winner == board.turn),
                    reason=end.termination.name, nodes=0)
    info = engine.analyse(child, chess.engine.Limit(nodes=BUDGET), game=object())
    return dict(points=info["wdl"].pov(board.turn).expectation(), nodes=info["nodes"],
                depth=info["depth"])


def moves(small, large, boards):
    import mlx.core as mx
    data, rows = inputs(boards)
    args = [data[k] for k in ("x", "aux", "m", "legal")]
    a = np.asarray(small(*(mx.array(a) for a in args))[0])
    if not np.isfinite(a[data["legal"]]).all():
        raise ValueError("Nonfinite L1 policy")
    choices = {"l1": np.where(data["legal"], a, -np.inf), "archive_input": large(*args),
               "history": large(*args, boards=boards)}
    return [{key: row[z[i].argmax()][1].uci() for key, z in choices.items()}
            for i, row in enumerate(rows)]


def summarize(records):
    late = np.array([r["late"] for r in records])
    if (late.dtype != bool or not late.any() or late.all()
            or len({r["game"] for r in records}) != len(records)):
        raise ValueError("Need distinct games in two material groups")

    def points(player):
        return np.array([r["grade"][r["moves"][player]]["points"] for r in records])

    reference = points("l1")
    result = {}
    for name in ("archive_input", "history"):
        delta = points(name) - reference
        if not np.isfinite(delta).all() or (np.abs(delta) > 1).any():
            raise ValueError("Invalid scores")
        disagreed = np.array([r["moves"][name] != r["moves"]["l1"] for r in records])
        lo, hi = bootstrap(delta[:, None], late, seed=SEED)[0]
        result[name] = dict(change=float(delta.mean()), ci95=[float(lo), float(hi)],
                            disagreements=int(disagreed.sum()),
                            disagreements_only=float(delta[disagreed].mean()) if disagreed.any() else None,
                            late=float(delta[late].mean()), other=float(delta[~late].mean()),
                            better=int((delta > 0).sum()), worse=int((delta < 0).sum()))
    primary = result["archive_input"]
    return dict(games=len(records), late=int(late.sum()), **result,
                different_without_history=sum(r["moves"]["archive_input"] != r["moves"]["history"]
                                               for r in records),
                advance=bool(primary["ci95"][0] > 0 and primary["late"] >= -.01))


def grade(panel, weights, l1, engine, out, guard):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    sample = read(check(panel, PANEL))
    source = panel.with_name("source.json")
    histories = [dict(game=r["game"], line=r["line"]) for r in sample["rows"]]
    if (sample["source"] != digest(source) or read(source)["seed"] != SEED
            or len(histories) != 2 * PER_GROUP or select(histories, set()) != sample["rows"]):
        raise ValueError("Wrong or duplicate teacher panel")
    large = Teacher(weights)
    if EXPORTS[large.sha] != "f32":
        raise ValueError("Teacher check uses the CPU FP32 export")
    small = l1_long(check(l1, L1))
    out.mkdir(parents=True, exist_ok=True)
    check(engine, STOCKFISH)
    spec = dict(panel=digest(panel), l1=L1, network=NETWORK, export=large.sha, encoding=ENCODING,
                judge=STOCKFISH, options=OPTIONS, nodes=BUDGET, block=BLOCK,
                python_chess=chess.__version__, mlx=mx.__version__, evaluator=digest(Path(__file__)))
    save(out / "input.json", spec)
    stamp = digest(out / "input.json")
    records, files = [], {}
    with chess.engine.SimpleEngine.popen_uci(str(engine.resolve())) as player:
        player.configure(OPTIONS)
        for i in range(0, len(sample["rows"]), BLOCK):
            guard()
            path = out / f"block-{i:04d}.json"
            rows = sample["rows"][i:i+BLOCK]
            if not path.exists():
                boards = []
                for row in rows:
                    b = chess.Board()
                    for uci in row["line"]:
                        b.push_uci(uci)
                    boards.append(b)
                results = []
                for r, b, picks in zip(rows, boards, moves(small, large, boards), strict=True):
                    guard()
                    judged = {u: evaluate(player, b, u) for u in sorted(set(picks.values()))}
                    results.append(dict(game=r["game"], late=r["late"], moves=picks, grade=judged))
                save(path, dict(input=stamp, start=i, results=results))
            chunk = read(path)
            if (chunk["input"] != stamp or chunk["start"] != i
                    or [(r["game"], r["late"]) for r in chunk["results"]] != [(r["game"], r["late"]) for r in rows]):
                raise ValueError("Different teacher inputs on resume")
            records.extend(chunk["results"])
            files[path.name] = digest(path)
            print(len(records), "judged", flush=True)
    result = summarize(records)
    save(out / "results.json", dict(input=stamp, files=files, **result))
    print(result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "weights", "l1", "engine", "out", "stop"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()

    def guard():
        if args.stop.exists() or (args.out / "STOP").exists():
            raise InterruptedError("Teacher check stopped")
    guard()
    grade(args.panel, args.weights, args.l1, args.engine, args.out, guard)


if __name__ == "__main__":
    main()
