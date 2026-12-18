import unittest
import chess
import numpy as np

from benchmarks.data.queen_distance import board_at, orbits, state
from benchmarks.training.finish_replay import endings
from benchmarks.training.queen_trial import masks


class QueenTests(unittest.TestCase):
    def test_orbits_match_board_symmetries_and_keep_side_to_move(self):
        reps, index = orbits()
        b = chess.Board("8/5Q2/8/8/8/8/5K1k/8 w - - 0 1")
        ix = state(b, index)
        for transform in (chess.flip_vertical, chess.flip_horizontal, chess.flip_diagonal):
            self.assertEqual(state(b.transform(transform), index), ix)
        self.assertEqual(state(b.mirror(), index), ix)
        canonical = board_at(reps[ix//2], ix%2)
        self.assertEqual(state(canonical, index), ix)
        b.turn = not b.turn
        self.assertNotEqual(state(b, index), ix)

    def test_equal_size_control_is_a_subset_of_winning_moves(self):
        b = chess.Board("8/5Q2/8/8/8/8/5K1k/8 w - - 0 1").mirror()
        actions = [m.uci() for m in b.legal_moves]
        row = dict(fen=b.fen(), optimal=actions[2:4], winning=actions[1:-1])
        data = endings([dict(row, target=row["optimal"])])
        masks_ = masks(data, [row], 631)
        self.assertEqual(masks_["wdl"].sum(), len(actions)-2)
        self.assertEqual(masks_["subset"].sum(), 2)
        self.assertFalse((masks_["subset"] & ~masks_["wdl"]).any())
        np.testing.assert_equal(masks_["distance"], data["good"])


if __name__ == "__main__":
    unittest.main()
