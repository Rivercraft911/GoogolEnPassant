"""Replay games.pgn and check summary.json with python-chess and NumPy.

    python -m benchmarks.selfplay.verify_half_arena MATCH_DIR
    python -m benchmarks.selfplay.verify_half_arena MATCH_DIR --openings book.json \
        --candidate compact.safetensors --pawn pawn.safetensors

Without a book, compare the first ten plies within each pair. Supply the book
to check exact histories and support other opening lengths. Optional weights
are hashed only. This checks game records without regenerating model choices.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import chess
import chess.pgn
import numpy as np


def require(valid, message):
    if not valid:
        raise ValueError(message)


class Reader(chess.pgn.GameBuilder):
    def visit_result(self, result):
        require(self.game.headers["Result"] == result, "PGN header and movetext disagree")
        self.game.movetext_result = result


def replay(game, opening, cap, white, label):
    board = chess.Board()
    moves = list(game.mainline_moves())
    size = len(opening)
    count = len(moves) - size
    require(0 < count <= cap, f"{label} invalid number of decisions")
    require([m.uci() for m in moves[:size]] == opening, f"{label} opening mismatch")
    for ply, move in enumerate(moves):
        require(not board.outcome(claim_draw=True) and board.is_legal(move),
                f"{label} illegal move or earlier termination at ply {ply + 1}")
        if ply == size:
            fen = board.fen()
        if ply >= size:
            require(move.promotion in (None, chess.QUEEN), f"{label} underpromotion")
        board.push(move)

    end = board.outcome(claim_draw=True)
    require(end or count == cap, f"{label} stopped before cap")
    reason = end.termination.name if end else "PLY_LIMIT"
    result = end.result() if end else "*"
    require(getattr(game, "movetext_result", None) == result and game.headers["EndReason"] == reason,
            f"{label} wrong result or termination")
    score = None if not end else .5 if end.winner is None else int(end.winner == white)
    return fen, count, reason, score


def verify(folder, openings=None, candidate=None, pawn=None):
    report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    n, cap = report["opening_pairs"], report["cap"]
    require(n > 0 and 1 <= cap <= 256, "Invalid pair count or cap")
    players = report["candidate"], report["opponent"]
    challengers = ("compact-reply", "echo", "echo-single", "workspace", "echo-workspace", "echo-recall")
    require(players[0] in challengers and players[1] in ("pawn", "pawn-full") + challengers
            and players[0] != players[1], "Wrong players")
    pgn = folder / "games.pgn"
    checked = []
    for name, path in (("pgn", pgn), ("openings", openings), (players[0], candidate), (players[1], pawn)):
        if path is not None:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            require(digest == report["sha256"][name], f"Digest mismatch for {name}")
            checked.append(name)
    book = json.loads(openings.read_text(encoding="utf-8")) if openings else None
    require(book is None or len(book) >= n, "Incomplete book")

    points, reasons, endpoints, bounds = Counter(), Counter(), set(), []
    plies = 0
    with pgn.open(encoding="utf-8") as stream:
        for i in range(n):
            pair = []
            row = book[i] if book is not None else {}
            require(row.get("index", i) == i, f"Wrong book index at {i}")
            opening = row["uci"] if book is not None else None
            for white in (False, True):
                label = f"Round {i + 1}, candidate {'white' if white else 'black'}"
                game = chess.pgn.read_game(stream, Visitor=Reader)
                require(game and not game.errors and game.board().fen() == chess.STARTING_FEN,
                        f"{label} invalid or missing game")
                h = game.headers
                require((h["White"], h["Black"]) == (players if white else players[::-1])
                        and h["Round"] == str(i + 1), f"{label} pairing mismatch")
                if opening is None:
                    opening = [m.uci() for m in list(game.mainline_moves())[:10]]
                fen, count, reason, score = replay(game, opening, cap, white, label)
                require(row.get("fen", fen) == fen, f"{label} wrong opening position")
                endpoints.add(tuple(fen.split()[:4]))
                reasons[reason] += 1
                points[score] += 1
                pair.append(score)
                plies += count
            low = sum(x for x in pair if x is not None) / 2
            bounds.append((low, low + pair.count(None) / 2))
        require(chess.pgn.read_game(stream) is None, "Unexpected extra game")
    require(len(endpoints) == n, "Repeated opening endpoint")

    complete = [lo for lo, hi in bounds if lo == hi]
    score_bounds = np.mean(bounds, axis=0).tolist()
    seed, reps, interval = 9396148, 20_000, None
    if n >= 32:
        rng = np.random.default_rng(seed)
        samples = np.array(bounds)[rng.integers(n, size=(reps, n))].mean(axis=1)
        interval = [float(np.percentile(samples[:, j], q)) for j, q in enumerate((2.5, 97.5))]
    expected = dict(games=2 * n, complete_pairs=len(complete), wins=points[1], draws=points[.5],
                    losses=points[0], truncated=points[None], reasons=dict(reasons),
                    pairs_won=sum(x > .5 for x in complete), pairs_tied=complete.count(.5),
                    pairs_lost=sum(x < .5 for x in complete), observed_score_bounds=score_bounds,
                    score=None if points[None] else score_bounds[0], paired_bootstrap_95pct=interval,
                    bootstrap_seed=seed, bootstrap_replicates=reps)
    for field, value in expected.items():
        require(report[field] == value, f"{field} expected {value}, found {report[field]}")
    return dict(verified=True, model_plies=plies, hashes_checked=checked, **expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--opponent-weights", "--pawn", dest="pawn", type=Path)
    for field in ("openings", "candidate"):
        parser.add_argument("--" + field, type=Path)
    try:
        print(json.dumps(verify(**vars(parser.parse_args())), allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
