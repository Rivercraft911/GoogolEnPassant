import unittest
from random import Random

import chess
import numpy as np

from benchmarks.selfplay import v64_fast as fast
from benchmarks.selfplay.rev2_pairs import inputs


class FastTests(unittest.TestCase):
    def test_encoding_matches_old_inputs(self):
        boards = [chess.Board(fen) for fen in (
            "r3k2r/8/8/8/8/8/8/R3K2R b Qk - 0 1",
            "k7/8/8/3Pp3/8/8/8/7K w - e6 0 1",
            "k7/8/8/8/4Pp2/8/8/7K b - e3 0 1",
            "k2r4/8/8/3Pp3/8/8/8/3K4 w - e6 0 1",
            "k7/6P1/8/8/8/8/8/7K w - - 0 1",
            "k7/8/8/8/8/8/4p3/7K b - - 0 1",
        )]
        rng = Random(64)
        b = chess.Board()
        for _ in range(256):
            boards.append(b.copy())
            b.push(rng.choice(list(b.legal_moves)))
            if b.outcome():
                b.reset()
        ref, old_moves = inputs(boards)
        new, moves = fast.inputs(boards)
        self.assertEqual(old_moves, moves)
        for key in ref:
            np.testing.assert_array_equal(ref[key], new[key], strict=True)

    def test_claim_before_repeating_move_and_from_history(self):
        line = "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1".split()
        for split in range(len(line)):
            b = chess.Board()
            for move in line[:split]:
                b.push_uci(move)
            ref = fast.Claims(b)
            for move in line[split:]:
                outcome = ref.push(b.parse_uci(move))
                self.assertEqual(outcome, b.outcome(claim_draw=True))
            self.assertEqual(outcome.termination, chess.Termination.THREEFOLD_REPETITION)
            self.assertFalse(b.is_repetition(3))

    def test_fifty_move_prospective_claim_and_reset(self):
        b = chess.Board("k7/8/8/8/8/8/6PR/7K w - - 98 60")
        ref = fast.Claims(b)
        self.assertEqual(ref.push(b.parse_uci("h2h3")).termination, chess.Termination.FIFTY_MOVES)
        b = chess.Board()
        ref = fast.Claims(b)
        for move in "g1f3 g8f6 f3g1 f6g8 e2e4".split():
            self.assertIsNone(ref.push(b.parse_uci(move)))
        self.assertFalse(ref.repeat)
        self.assertEqual(len(ref.seen), 1)

    def test_reject_other_rules_and_no_moves(self):
        with self.assertRaises(ValueError):
            fast.Claims(chess.Board(chess960=True))
        for boards in ([], [chess.Board(None)], [chess.Board(chess960=True)]):
            with self.assertRaises(ValueError):
                fast.inputs(boards)
