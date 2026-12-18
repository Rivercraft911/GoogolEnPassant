import unittest
from unittest.mock import Mock

import chess

from benchmarks.reporting.rev2_lines import by_length, endings, first_loss


def case(*correct):
    return dict(correct=list(correct), first=correct[0], solved=all(correct))


class LineTests(unittest.TestCase):
    def test_solver_turns_and_seeds_keep_all_misses(self):
        first = dict(a=case(True, False), b=case(True, True, True), c=case(False, True, True, True))
        second = dict(c=case(True, True, True, True), a=case(True, True), b=case(False, False, False))
        report = by_length(dict(candidate=[first, second], archive=[second, second]))
        self.assertEqual(report["two"]["paired"]["change"], -.5)
        self.assertEqual(report["three"]["paired"]["change"], .5)
        self.assertEqual(report["four_plus"]["paired"]["cases"], 1)
        self.assertEqual(report["two"]["counts"]["candidate"]["missed_later"], 1)
        self.assertEqual(report["four_plus"]["counts"]["candidate"]["missed_first"], 1)

    def test_unequal_lengths_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Different puzzle"):
            by_length(dict(candidate=[dict(a=case(True, False, True))],
                           archive=[dict(a=case(True, True))]))

    def test_stalemate_has_no_table_lookup_after_game_ends(self):
        fen = "7k/5K2/4Q3/8/8/8/8/8 w - - 0 1"
        board = chess.Board(fen)
        self.assertTrue(board.is_valid())
        board.push_uci("e6g6")
        self.assertTrue(board.is_stalemate())
        table = Mock()
        table.probe_wdl.side_effect = [2]
        row = dict(line=["e6g6"], reason="STALEMATE", success=False, wdl=2, kind="KQvK")
        result = endings(dict(candidate=[{fen: row}], archive=[{fen: dict(row, success=True)}]), table)
        self.assertEqual(result["KQvK"]["counts"]["candidate"]["first_event"], {"stalemate": 1})
        self.assertEqual(result["KQvK"]["paired"]["change"], -1.)

    def test_first_nonwinning_ply_precedes_later_termination(self):
        fen = "7k/P7/8/8/8/8/8/1K6 w - - 0 1"
        row = dict(line=["a7a8q", "h8h7", "a8a1", "h7h6"], success=False, wdl=2)
        table = Mock()
        table.probe_wdl.side_effect = [2, -2, 2, 0]
        self.assertEqual(first_loss(fen, row, table), dict(phase="after", event="draw", ply=3, player_move=True))
        table.probe_wdl.side_effect = [2, 0]
        self.assertEqual(first_loss(fen, row, table)["phase"], "promoting")
        table.probe_wdl.side_effect = [2, -2, 0]
        with self.assertRaisesRegex(ValueError, "opponent"):
            first_loss(fen, row, table)

    def test_claim_draw_with_a_tablebase_win(self):
        fen = "7k/8/8/8/8/3Q4/8/1K6 w - - 98 1"
        record = dict(line=["d3a3"], reason="FIFTY_MOVES", wdl=2, success=False)
        table = Mock()
        table.probe_wdl.return_value = 2
        self.assertEqual(first_loss(fen, record, table)["event"], "fifty_moves")
