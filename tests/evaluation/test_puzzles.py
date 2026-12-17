import unittest

import chess
import mlx.core as mx

from gep.board import uci_to_idx
from gep.evaluation.puzzles import score


class ScriptedPlayer:
    """Prefer the specified moves in the model's side-to-move coordinates."""

    def __init__(self, *moves):
        self.picks = iter(moves)

    def __call__(self, pieces, aux, moves, legal):
        targets = mx.array([uci_to_idx(next(self.picks), False) for _ in range(len(pieces))])
        indices = moves[:, :, 0] * 64 + moves[:, :, 1]
        return mx.where(legal, indices == targets[:, None], -1e9), None, None


class PuzzleTests(unittest.TestCase):
    def test_full_line_and_first_decision(self):
        puzzle = dict(FEN=chess.STARTING_FEN, Moves="e2e4 e7e5 g1f3 b8c6")
        # Black plays the whole line, misses only the second move, then misses the first.
        player = ScriptedPlayer("e2e4", "b1c3", "e2e4", "d2d3", "c2c4", "b1c3")
        with mx.stream(mx.cpu):
            result = score(player, [puzzle] * 3, batch=3)
        self.assertEqual(result, dict(total=3, solved=1, first=2, decisions=6))

    def test_different_mating_move_counts(self):
        puzzle = dict(FEN="6k1/4Q3/6K1/8/8/8/8/8 b - - 0 1", Moves="g8h8 e7f8")
        with mx.stream(mx.cpu):
            self.assertEqual(score(ScriptedPlayer("e7g7"), [puzzle])["solved"], 1)

    def test_queen_does_not_match_an_underpromotion(self):
        fen = "6k1/P7/8/8/8/8/8/6K1 b - - 0 1"
        puzzles = [dict(FEN=fen, Moves="g8h8 a7a8" + piece) for piece in "qn"]
        with mx.stream(mx.cpu):
            self.assertEqual(score(ScriptedPlayer("a7a8", "a7a8"), puzzles)["solved"], 1)

    def test_tied_scores_follow_legal_order(self):
        puzzle = dict(FEN=chess.STARTING_FEN, Moves="e2e4 g8h6")
        # No legal move matches the script, so all legal logits tie.
        with mx.stream(mx.cpu):
            self.assertEqual(score(ScriptedPlayer("a1a8"), [puzzle])["solved"], 1)
