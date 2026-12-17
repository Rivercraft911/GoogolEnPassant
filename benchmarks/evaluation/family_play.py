"""Rank moves with Blunder, Book or Holy Hell and its training record."""
import argparse
from pathlib import Path

import chess
import mlx.core as mx

from benchmarks.evaluation.family_eval import load_checkpoint
from gep.play import parse_position, show_moves


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="Weights with a matching .json record")
    parser.add_argument("--fen", default=chess.STARTING_FEN, help="Quoted position in FEN")
    parser.add_argument("--top", type=int, default=5, help="Number of moves to show")
    args = parser.parse_args(argv)
    board = parse_position(parser, args)
    try:
        with mx.stream(mx.cpu):
            player, _ = load_checkpoint(args.weights)
            show_moves(player, board, args.top)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
