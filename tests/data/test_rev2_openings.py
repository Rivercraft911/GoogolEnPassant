import unittest

import chess
import numpy as np

from benchmarks.data.rev2_openings import partition, placement, replay, validate, views


POLICY = "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5".split()
UNIFORM = "d2d4 d7d5 g1f3 g8f6 c2c4 e7e6 b1c3 f8e7".split()


class OpeningTests(unittest.TestCase):
    def test_fresh_balanced_mix(self):
        def books():
            return partition({0: [], 1: POLICY}, {2: UNIFORM, 3: []}, {0, 3},
                             np.random.default_rng(42), dict(dev=2))

        self.assertEqual(books(), dict(dev=[POLICY, UNIFORM]))
        x = validate(books(), set(), set(), dict(dev=2))
        self.assertEqual(x.dtype, np.uint8)
        self.assertEqual(x.shape, (2, 64))
        np.testing.assert_array_equal(x[0], replay(POLICY)[1])
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            partition({}, {}, set(), np.random.default_rng(1), dict(dev=2))

    def test_reject_old_transposition_or_cross_book_duplicate(self):
        books = dict(dev=[POLICY, UNIFORM])
        prefix, _ = replay("g1f3 g8f6 d2d4 d7d5".split())
        with self.assertRaisesRegex(ValueError, "Repeated"):
            validate(books, {prefix}, set(), dict(dev=2))
        with self.assertRaisesRegex(ValueError, "Repeated"):
            validate(dict(**books, reserve=books["dev"]), set(), set(), dict(dev=2, reserve=2))

    def test_match_all_placement_views(self):
        board = chess.Board()
        for move in POLICY:
            board.push_uci(move)
        key = placement(board)
        self.assertEqual(len(set(views(key))), 4)
        self.assertIn(replay(POLICY)[1].tobytes(), set(views(key)))
        board.turn = not board.turn
        self.assertEqual(placement(board.transform(chess.flip_horizontal)), key)
        with self.assertRaisesRegex(ValueError, "Repeated"):
            validate(dict(dev=[POLICY, UNIFORM]), set(), {key}, dict(dev=2))

    def test_reject_early_termination_null_and_wrong_mix(self):
        for line in ("f2f3 e7e5 g2g4 d8h4", "e2e4 e7e5 g1f3 0000"):
            with self.assertRaisesRegex(ValueError, "terminal"):
                replay(line.split())
        with self.assertRaisesRegex(ValueError, "mix"):
            validate(dict(dev=[UNIFORM, POLICY]), set(), set(), dict(dev=2))
