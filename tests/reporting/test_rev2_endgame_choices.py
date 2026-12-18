import unittest
from unittest.mock import Mock

import chess
import numpy as np

from benchmarks.reporting.rev2_endgame_choices import decisions, mistake, proportions, retains, summarize


FEN = "7k/5K2/4Q3/8/8/8/8/8 w - - 0 1"


class EndgameChoicesTest(unittest.TestCase):
    def test_stalemate_and_mate_override_wdl_and_restore_the_history(self):
        board = chess.Board(FEN)
        tb = Mock()
        for name, result in [("e6g6", False), ("e6h3", True)]:
            self.assertEqual(retains(board, board.parse_uci(name), tb), result)
            self.assertEqual(board.fen(), FEN)
            self.assertEqual(board.move_stack, [])
        tb.probe_wdl.assert_not_called()

    def test_a_claim_is_immediate_even_if_a_fresh_clock_wins(self):
        board = chess.Board(FEN)
        board.halfmove_clock = 98
        tb = Mock()
        tb.probe_wdl.return_value = -2
        self.assertFalse(retains(board, board.parse_uci("e6d6"), tb))
        tb.probe_wdl.assert_not_called()
        board.halfmove_clock = 0
        self.assertTrue(retains(board, board.parse_uci("e6d6"), tb))
        tb.probe_wdl.return_value = -1
        self.assertFalse(retains(board, board.parse_uci("e6d6"), tb))

    def test_forbid_underpromotions(self):
        board = chess.Board("7k/P7/8/8/8/8/5K2/8 w - - 0 1")
        with self.assertRaisesRegex(ValueError, "queen-only"):
            retains(board, board.parse_uci("a7a8n"), Mock())

    def test_review_starts_before_the_loss(self):
        tb = Mock()
        tb.probe_wdl.return_value = 2
        record = dict(line=["e6g6"], wdl=2, reason="STALEMATE", success=False)
        board, move, event = mistake(FEN, record, tb)
        self.assertEqual((board.fen(), move, event["event"]), (FEN, "e6g6", "stalemate"))

    def test_failed_probes_restore_the_original_board(self):
        board = chess.Board(FEN)
        table = Mock()
        table.probe_wdl.side_effect = KeyError("missing table")
        with self.assertRaises(KeyError):
            retains(board, board.parse_uci("e6d6"), table)
        self.assertEqual(board.fen(), FEN)
        self.assertEqual(board.move_stack, [])

    def test_action_order_and_probability_mass(self):
        kept = {"x": True, "y": False, "z": True}
        item = decisions(["y", "x", "z"], kept, dict(l1=[.5, .2, .3], bt4=[.1, .2, .7]))
        self.assertEqual(item["outcome"], "bt4_only")
        self.assertAlmostEqual(item["l1"]["mass"], .5)
        self.assertAlmostEqual(item["bt4"]["mass"], .9)
        self.assertEqual(item["bt4"]["move"], "z")
        report = proportions([item, item])
        self.assertEqual(report["choices"]["bt4_only"], 2)
        self.assertEqual(report["with_alternative"], 2)
        self.assertAlmostEqual(report["mean_uniform"], 2/3)

    def test_separate_common_starts_from_repeated_student_errors_and_defender_claims(self):
        kept = {"win": True, "draw": False}
        root = decisions(["win", "draw"], kept, dict(l1=[.8, .2], bt4=[.1, .9]))
        initial = [dict(**root, actual=[True, False, True]) for _ in range(1024)]
        errors = [dict(**root, seed=s, event="stalemate") for s in [1, 1, 2]]
        result = summarize(initial, errors, 2, 5)
        self.assertEqual(result["initial"]["candidate_kept"], [1024, 0, 1024])
        self.assertEqual(result["initial"]["bt4_vs_l1"]["change"], -1.)
        self.assertEqual(result["slips"]["choices"]["l1_only"], 3)
        self.assertEqual(result["by_seed"]["1"]["cases"], 2)
        self.assertEqual(result["by_event"]["stalemate"]["cases"], 3)
        self.assertEqual(result["defender_turn"], 2)

    def test_invalid_support_or_probabilities(self):
        kept = {"a": True, "b": False}
        for names, p in [(["a", "a"], [.5, .5]), (["a"], [1]), (["a", "b"], [.5]),
                         (["a", "b"], [1.1, -.1]), (["a", "b"], [np.nan, 1])]:
            with self.assertRaises(ValueError):
                decisions(names, kept, dict(l1=p, bt4=p))
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            summarize([], [], 0, 0)


if __name__ == "__main__":
    unittest.main()
