"""Greedy full-line ChessBench evaluation, following the project's student_puzzles grader.

Public input: https://storage.googleapis.com/searchless_chess/data/puzzles.csv
Move encoding and legal order come from Pawn (see licenses/Pawn.txt).
"""
import argparse
import csv
import json
from itertools import islice
from pathlib import Path

import chess

from .board import legal_moves, predict


def read_puzzles(path):
    """Read the full public set in file order. Slice the result for a quick check."""
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 10_000 or len({p["PuzzleId"] for p in rows}) != 10_000:
        raise ValueError("Expected 10,000 unique puzzle IDs")
    return rows


def _decisions(puzzles):
    for i, puzzle in enumerate(puzzles):
        board = chess.Board(puzzle["FEN"])
        line = puzzle["Moves"].split()
        if not line or len(line) % 2:
            raise ValueError("Expected pairs of opponent and solver moves")
        for ply in range(0, len(line), 2):
            board.push_uci(line[ply])
            position = board.copy(stack=False)
            target = board.push_uci(line[ply + 1])
            yield i, position, target, ply == 0, ply + 2 == len(line)


def score(player, puzzles, batch=128, *, return_solved=False):
    """Check every solver turn, optionally returning solved_flags in puzzle order."""
    if batch < 1 or len(puzzles) == 0:
        raise ValueError("Expected a positive batch size and at least one puzzle")
    solved = [True] * len(puzzles)
    first = decisions = 0
    pending = _decisions(puzzles)
    while chunk := list(islice(pending, batch)):
        logits, flips = predict(player, [item[1] for item in chunk])
        for item, scores, flip in zip(chunk, logits, flips, strict=True):
            i, board, target, first_turn, last = item
            # Preserve python-chess order on ties. Only queen promotions are available.
            _, best = max(legal_moves(board, flip), key=lambda pair: scores[pair[0]])
            correct = best == target
            if not correct:
                board.push(best)
                correct = board.is_checkmate()
                if correct and not last:
                    raise ValueError(f"Unexpected early mate in {puzzles[i]['PuzzleId']}")
            solved[i] &= correct
            first += first_turn and correct
            decisions += 1
    result = dict(total=len(puzzles), solved=sum(solved), first=first, decisions=decisions)
    if return_solved:
        result["solved_flags"] = solved
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    from .scale_core import ARCH
    parser.add_argument("base", type=Path)
    parser.add_argument("--arch", choices=list(ARCH), default="reply")
    parser.add_argument("--rounds", type=int, choices=(0, 1, 2))
    parser.add_argument("puzzles", type=Path)
    heads = parser.add_mutually_exclusive_group()
    heads.add_argument("--peer", type=Path)
    heads.add_argument("--dual", type=Path)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--limit", type=int, help="score just the first N puzzles")
    args = parser.parse_args(argv)
    if args.batch < 1 or (args.limit is not None and not 1 <= args.limit <= 10_000):
        parser.error("Use a positive batch and a limit between 1 and 10000")
    from .play import load_player

    try:
        puzzles = read_puzzles(args.puzzles)[:args.limit]
        player = load_player(args.base, peer=args.peer, dual=args.dual, threshold=args.threshold,
                             arch=args.arch, rounds=args.rounds)
        print(json.dumps(score(player, puzzles, args.batch)))
    except (KeyError, ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
