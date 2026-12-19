"""Audit threefold draws from the verified timed games without changing their scores."""

import argparse
from collections import Counter
from pathlib import Path

import chess
import chess.engine

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_league import RIVALS
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.evaluation.rev2_strength import jobs, validate
from benchmarks.evaluation.rev2_teacher import OPTIONS

NODES = 16_384
LOW, HIGH = .20, .80


def analyze(engine, board):
    result = engine.analyse(board, chess.engine.Limit(nodes=NODES), game=object())
    move = result["pv"][0]
    if not board.is_legal(move):
        raise ValueError("Illegal proposed move")
    return move, result["wdl"]


def diagnose(game, engine):
    """Distinguish board evaluation from an alternative in the actual game."""
    board = chess.Board()
    for uci in game["line"]:
        if not board.push_uci(uci):
            raise ValueError("Null move")
    if (game["result"] != "1/2-1/2" or game["reason"] != "THREEFOLD_REPETITION"
            or not board.can_claim_threefold_repetition()):
        raise ValueError("Expected a repetition draw")
    neural = game["candidate_white"]
    # Keep the clocks, castling and en passant rights. Remove only the move stack.
    _, wdl = analyze(engine, board.copy(stack=False))
    points = wdl.pov(neural).expectation()
    counts = Counter(draws=1, neural_claim=int(board.turn == neural),
                     behind=int(points <= LOW), ahead=int(points >= HIGH))
    # The last move may have been the neural player's. Never examine a book move.
    while len(board.move_stack) > game["opening_plies"]:
        actual = board.pop()
        if board.turn != neural:
            best, wdl = analyze(engine, board)
            alternative = best != actual and wdl.pov(board.turn).expectation() >= HIGH
            counts.update(engine_decisions=1, strong_alternative=int(alternative),
                          both=int(alternative and points <= LOW))
            break
    return counts


def summarize(folder, plan, grade, engine, guard):
    manifest = read(check(folder / "manifest.json", plan))
    report = read(check(folder / "report.json", grade))
    if report["manifest"] != plan or manifest["engine"] != RIVALS["stockfish64"][1]:
        raise ValueError("Different rating run or engine")
    players, starts = manifest["players"], manifest["starts"]
    totals = {name: {str(level): Counter() for level in manifest["levels"]} for name in players}
    done = set()
    for block, ids, level, name in jobs(starts, players):
        guard()
        key = f"{block:02d}-{level}-{name}.json"
        match = read(check(folder / key, report["blocks"][key]))
        seed = starts[ids[0]]["slot"] if len(players[name]) > 1 else 0
        identity = dict(manifest=plan, starts=ids, level=level, name=name,
                        weights=players[name][seed]["weights_sha256"])
        validate(match, identity, [starts[j]["line"] for j in ids])
        counts = totals[name][str(level)]
        counts.update(games=len(match["games"]), moves=match["moves"], nodes=match["nodes"])
        for game in match["games"]:
            if game["reason"] == "THREEFOLD_REPETITION":
                guard()
                counts.update(diagnose(game, engine))
        done.add(key)
        if len(done) % 21 == 0:
            print(len(done), "of", len(report["blocks"]), "blocks", flush=True)
    if done != set(report["blocks"]):
        raise ValueError("Unexpected blocks")
    combined = {}
    for name, levels in totals.items():
        all_levels = Counter()
        for level, counts in levels.items():
            reference = report["levels"][name][level]
            if (counts["draws"] != reference.get("repetitions", 0)
                    or any(counts[k] != reference[k] for k in ("games", "moves", "nodes"))):
                raise ValueError("Counts differ from the original grade")
            all_levels.update(counts)
        combined[name] = all_levels
    if sum(c["games"] for c in combined.values()) != report["games"]:
        raise ValueError("Wrong game total")
    return dict(manifest=plan, report=grade, engine=manifest["engine"], options=OPTIONS, nodes=NODES,
                low=LOW, high=HIGH, players=combined, levels=totals, code=digest(Path(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--report-sha256", required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    folder = work / "v63/strength"

    def guard():
        if any(p.exists() for p in (folder/"STOP", work/"v63/control/STOP", work/"v27/control/STOP")):
            raise InterruptedError("Repetition review stopped")

    guard()
    path, stamp = RIVALS["stockfish64"]
    with chess.engine.SimpleEngine.popen_uci(str(check(work / path, stamp))) as engine:
        if engine.id["name"] != "Stockfish 19":
            raise ValueError("Expected Stockfish 19")
        engine.configure(OPTIONS)
        result = summarize(folder, args.manifest_sha256, args.report_sha256, engine, guard)
    guard()
    save(folder / "repetitions.json", result)
    print("Review", digest(folder / "repetitions.json"))


if __name__ == "__main__":
    main()
