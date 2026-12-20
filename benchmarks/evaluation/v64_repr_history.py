"""Check action conflicts where 10M Book revisited its own position before a draw.

Read only the V63 development matches. Preserve full game prefixes for Stockfish
while requiring exactly the same model input and legal choices across visits.
"""
import argparse
from collections import Counter
from pathlib import Path

import chess
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.data.v64_repr import guard
from benchmarks.evaluation import rev2_matches as matches
from benchmarks.evaluation.v64_repr import BUDGETS, OPTIONS, STOCKFISH, engine_for, grade
from gep.board import encode_fen, legal_moves


SOURCE = "c158b1463e54355ce2024f4eb8253bce696f869ad028e2be5917a3fc7d1b7cb0"
SOURCE_PATH = Path(__file__).resolve().parents[1] / "results/v63-endpoint-games.json"
MARGIN = 100  # Engine point units are 1/2000. A margin of 100 is 0.05.
HIGH = 1600
RECHECK = 65_536
REPEAT = "THREEFOLD_REPETITION"


def match_path(work, rival, seed):
    v = work / "v63"
    if seed in (6371, 6372):
        return v / f"league/short-book-final/echo-vs-{rival}/{seed}"
    if seed not in (6221, 6222, 6223):
        raise ValueError("Unknown 10M Book")
    if rival == "pawn":
        return v / f"size/matches/book-vs-pawn/10/{seed-6221}"
    return v / f"size/endpoint-games/book-10m-vs-l1/{seed}"


def records(work):
    guard(work)
    source = matches.read(check(SOURCE_PATH, SOURCE))
    openings = matches.book(check(work / "v63/openings/final.json", source["openings"]))
    if source["role"] != "development" or len(openings) != 96:
        raise ValueError("Expected V63 development starts")
    for rival, weights in (("l1", matches.L1), ("pawn", matches.PAWN)):
        for run in source["scores"][f"book-vs-{rival}"]["10"]["by_seed"]:
            seed = run["seed"]
            root = match_path(work, rival, seed)
            meta = matches.read(check(root / "summary.json", run["receipt"]))
            candidate = meta["candidate"]
            if (candidate["weights_sha256"] != run["weights"] or candidate["seed"] != seed
                    or candidate["positions"] != 10_000_000 or candidate["size"] != "book"
                    or meta["opponent"]["weights_sha256"] != weights
                    or meta["openings_sha256"] != source["openings"] or meta["games"] != 192):
                raise ValueError("Different game provenance")
            check(root / "manifest.json", meta["manifest_sha256"])
            games = []
            for start in range(0, len(openings), matches.BLOCK):
                guard(work)
                name = f"block-{start:06}.json"
                raw = matches.read(check(root / name, meta["blocks_sha256"][name]))
                if raw["manifest_sha256"] != meta["manifest_sha256"]:
                    raise ValueError("Wrong history source")
                matches.replay(raw["games"], openings[start:start+matches.BLOCK], meta["cap"], start)
                games.extend(raw["games"])
            if Counter(g["reason"] for g in games) != meta["reasons"]:
                raise ValueError("Game totals changed")
            yield rival, seed, games


def signature(board):
    x, castle, ep, flip = encode_fen(board.fen())
    return x.tobytes(), castle, ep, flip, tuple(legal_moves(board, flip))


def repeated(game):
    """Compare Book's last decision to its earlier occurrence outside the opening."""
    if game["reason"] != REPEAT or game["result"] != "1/2-1/2":
        raise ValueError("Expected a repetition draw")
    board = chess.Board()
    for uci in game["line"]:
        if not board.push_uci(uci):
            raise ValueError("Null move")
    if not board.can_claim_threefold_repetition():
        raise ValueError("No final claim")
    while board.move_stack:
        board.pop()
        if board.turn == game["candidate_white"]:
            break
    ply = len(board.move_stack)
    if ply < game["opening_plies"]:
        return None
    suffix = game["line"][ply:]
    last = board.copy()
    state = signature(last)
    while len(board.move_stack) > game["opening_plies"]:
        board.pop()
        if board.turn == last.turn and signature(board) == state:
            earlier = len(board.move_stack)
            if game["line"][earlier:earlier+len(suffix)] != suffix:
                raise ValueError("Different line after identical inputs")
            replay = board.copy()
            for uci in suffix:
                replay.push_uci(uci)
                if replay.outcome(claim_draw=True):
                    raise ValueError("First occurrence already ended")
            return board, last, suffix
    return None


def examine(work, engine, boards, nodes):
    """Independently force every queen-promotion policy choice in both histories."""
    if len(boards) != 2 or signature(boards[0]) != signature(boards[1]):
        raise ValueError("History comparison needs identical inputs and move order")
    values = {}
    for _, move in legal_moves(boards[0], False):
        values[move.uci()] = points = []
        for board in boards:
            guard(work)
            side = board.turn
            board.push(move)
            try:
                points.append(grade(engine, board, side, nodes))
            finally:
                board.pop()
    return values


def decide(scores, played):
    """Require a near-best move for each history across all supplied budgets."""
    names = list(scores[0])
    if played not in names or any(set(s) != set(names) for s in scores):
        raise ValueError("Changed moves")
    values = np.asarray([[s[m] for m in names] for s in scores])
    if (values.shape != (len(scores), len(names), 2) or values.dtype.kind not in "iu"
            or (values < 0).any() or (values > 2000).any()):
        raise ValueError("Bad score matrix")
    best = values.max(1, keepdims=True)
    good = best - values < MARGIN
    common = good.all(2).any(1)
    consistent = good.all(0).any(0).all()
    current = values[:, names.index(played)]
    later_high = values[:, :, 1] >= HIGH
    escape = later_high.all(0)
    return dict(conflict=bool((~common).all() and consistent),
                high=bool(escape.any()), high_first_ok=bool((escape & good[:, :, 0].all(0)).any()),
                played_fell=bool((current[:, 0] - current[:, 1] >= MARGIN).all()))


def evaluate(work, engine, game):
    visits = repeated(game)
    if visits is None:
        return None
    early, late, suffix = visits
    pair = (early, late)
    checks = [examine(work, engine, pair, BUDGETS[0])]
    obs = decide(checks, suffix[0])
    if obs["conflict"] or obs["high"] or obs["played_fell"]:
        checks.append(examine(work, engine, pair, BUDGETS[1]))
    result = dict(early=len(early.move_stack), late=len(late.move_stack), suffix=suffix, checks=checks)
    # Remove only history, preserving the distinct halfmove clocks. Treat this as
    # a diagnostic of the surviving conflicts rather than a new test population.
    if decide(checks, suffix[0])["conflict"]:
        clean = [b.copy(stack=False) for b in pair]
        result["no_stack"] = [examine(work, engine, clean, b) for b in BUDGETS]
    return result


def run(work):
    guard(work)
    path = work / "v64/repr/history"
    path.mkdir(parents=True, exist_ok=True)
    matches.save(path / "protocol.json", dict(source=SOURCE, engine=STOCKFISH, options=OPTIONS,
                                              budgets=list(BUDGETS), chess=chess.__version__,
                                              grade="last unbounded WDL", margin=MARGIN, high=HIGH))
    manifest = []
    with engine_for(work) as engine:
        for rival, seed, games in records(work):
            games_seen = matched = 0
            for i, game in enumerate(games):
                if game["reason"] != REPEAT:
                    continue
                guard(work)
                name = f"{rival}-{seed}-{i:03}.json"
                dest = path / name
                if not dest.exists():
                    row = evaluate(work, engine, game)
                    matches.save(dest, dict(rival=rival, seed=seed, ordinal=i, result=row))
                games_seen += 1
                matched += matches.read(dest)["result"] is not None
                manifest.append(dict(name=name, sha256=matches.digest(dest)))
            print(rival, seed, games_seen, "repetitions,", matched, "same inputs", flush=True)
    guard(work)
    matches.save(path / "index.json", manifest)


def recheck(work):
    """Stress-test selected conflicts at four times the second budget."""
    guard(work)
    path = work / "v64/repr/history"
    index = path / "index.json"
    selected = {}
    for entry in matches.read(index):
        item = matches.read(check(path / entry["name"], entry["sha256"]))
        if "no_stack" in (item["result"] or {}):
            selected[entry["name"]] = item
    confirmations = {}
    with engine_for(work) as engine:
        for rival, seed, games in records(work):
            for i, game in enumerate(games):
                name = f"{rival}-{seed}-{i:03}.json"
                if name not in selected:
                    continue
                early, late, suffix = repeated(game)
                if selected[name]["result"]["suffix"] != suffix:
                    raise ValueError("Changed candidate move")
                pair = [early, late]
                clean = [b.copy(stack=False) for b in pair]
                confirmations[name] = dict(history=examine(work, engine, pair, RECHECK),
                                           clean=examine(work, engine, clean, RECHECK))
                print(len(confirmations), "of", len(selected), "conflicts", flush=True)
    if confirmations.keys() != selected.keys():
        raise ValueError("Missing conflict")
    guard(work)
    matches.save(path / "recheck.json", dict(index=matches.digest(index), nodes=RECHECK,
                                              results=confirmations))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    work = parser.parse_args().work.resolve()
    if not (work / "v64/repr/history/index.json").exists():
        run(work)
    recheck(work)
