import unittest
import chess
import numpy as np

from benchmarks.reporting.rev2_teacher_games import BATCH, choose, compare


class TeacherPanelTest(unittest.TestCase):
    def test_play_greedily_with_queen_promotions_and_incomplete_batches(self):
        initial = chess.Board()
        pawn = chess.Board("7k/P7/8/8/8/8/5K2/8 w - - 0 1")
        sizes = []

        def policy(x, aux, moves, legal):
            sizes.append(len(x))
            p = np.zeros_like(legal, dtype=float)
            for i in range(len(x)):
                index = next((j for j, (source, _) in enumerate(moves[i]) if source == chess.A7), 0)
                p[i, index] = 1.
            return p

        boards = [initial] * (BATCH - 1) + [pawn, pawn]
        played = list(choose(policy, boards, lambda: None))
        self.assertEqual(sizes, [BATCH, 1])
        self.assertEqual(played[-2:], [pawn.parse_uci("a7a8q")] * 2)
        self.assertTrue(all(move in b.legal_moves for move, b in zip(played, boards, strict=True)))

    def test_padding_is_not_an_action(self):
        boards = [chess.Board(), chess.Board("7k/P7/8/8/8/8/5K2/8 w - - 0 1")]

        def padded(x, aux, moves, legal):
            return np.ones_like(legal) / legal.shape[1]

        with self.assertRaisesRegex(ValueError, "teacher policy"):
            list(choose(padded, boards, lambda: None))

    def test_measure_the_same_case_once(self):
        result = compare({"a": True, "b": False, "c": True}, {"c": True, "a": False, "b": False})
        self.assertEqual(result["cases"], 3)
        self.assertEqual(result["new"], 1)
        self.assertEqual(result["lost"], 0)
        self.assertEqual(result["both"], 1)
        self.assertEqual(result["neither"], 1)
        self.assertAlmostEqual(result["change"], 1/3)

    def test_mismatches_and_nonbinary_scores_are_rejected(self):
        for a, b in [({"a": True}, {"b": True}), ({"a": 1.}, {"a": True}), ({}, {})]:
            with self.assertRaisesRegex(ValueError, "aligned"):
                compare(a, b)


if __name__ == "__main__":
    unittest.main()
