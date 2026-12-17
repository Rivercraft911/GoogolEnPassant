import unittest

import chess
import numpy as np

from benchmarks.data.game_split import disjoint_rows, shuffled_outcomes, split
from gep.board import encode_boards


class GameSplitTests(unittest.TestCase):
    def test_split_groups_transpositions_and_color_reversals(self):
        first = dict(line="g1f3 g8f6 d2d4 d7d5 c2c4".split(), opening_plies=4)
        transposed = dict(line="d2d4 d7d5 g1f3 g8f6 c1f4".split(), opening_plies=4)
        second = dict(line="e2e4 c7c5".split(), opening_plies=2)
        reversed_colors = dict(line="c2c4 e7e5".split(), opening_plies=2)
        games = [first, second, transposed, reversed_colors, first.copy()]
        train, dev, report = split(games, holdout=1)
        self.assertCountEqual([train, dev], [[first, transposed, first], [second, reversed_colors]])
        self.assertEqual(split(reversed(games), holdout=1), (train[::-1], dev[::-1], report))
        with self.assertRaises(ValueError):
            split(games, holdout=2)

    def test_default_opening_and_holdout(self):
        prefix = "g1f3 g8f6 f3g1 f6g8 b1c3 b8c6 c3b1".split()
        games = [dict(line=prefix + [move]) for move in
                 "c6b8 a7a6 b7b6 d7d6 e7e6 f7f6 g7g6 h7h6 g8f6".split()]
        train, dev, report = split(games)
        self.assertEqual((len(train), len(dev), report["dev_families"]), (1, 8, 8))

    def test_placement_ignores_rights_turn_and_file_orientation(self):
        board = chess.Board()
        board.push_uci("e2e4")
        changed = board.copy()
        changed.castling_rights = 0
        other = board.copy()
        other.turn = chess.WHITE
        dev = [changed, board.transform(chess.flip_horizontal), other,
               other.transform(chess.flip_horizontal), chess.Board()]
        train_x = encode_boards([board])[0]
        dev_x = encode_boards(dev)[0]
        mask = disjoint_rows(dict(x=train_x), dict(x=dev_x))
        self.assertEqual(mask.dtype, bool)
        self.assertEqual(mask.tolist(), [False, False, False, False, True])

    def test_shuffle_interleaved_games_by_white_result(self):
        batch = dict(game=np.array([10, 20, 30, 10, 30, 30]),
                     ply=np.array([9, 8, 8, 10, 9, 11]),
                     outcome=np.array([2, 1, 2, 0, 0, 0], dtype=np.int32))
        labels = shuffled_outcomes(batch, seed=42)
        self.assertEqual(labels.dtype, np.int32)
        self.assertEqual(labels.tolist(), [0, 1, 0, 2, 2, 2])
        np.testing.assert_array_equal(labels, shuffled_outcomes(batch, seed=42))
        batch["outcome"][0] = 1
        with self.assertRaises(ValueError):
            shuffled_outcomes(batch, seed=42)
