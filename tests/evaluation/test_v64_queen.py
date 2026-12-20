import unittest

import chess

from benchmarks.data.v64_queen import INF
from benchmarks.evaluation.v64_queen import raw_state, verify, witness


class QueenGameTests(unittest.TestCase):
    def setUp(self):
        self.board = chess.Board("7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
        self.before = raw_state(self.board, True)
        end = self.board.copy()
        end.push_uci("g6g7")
        self.assertTrue(end.is_checkmate())
        self.after = raw_state(end, True)
        self.table = dict(a={(i, self.before): 1 for i in (0, 1)},
                          action={(i, self.before): self.after for i in (0, 1)})

    def test_witness_checks_length_and_winner_for_both_colors(self):
        for i in (0, 1):
            self.assertEqual(witness(self.before, i, self.table), "CHECKMATE")
            for wrong in (3, INF):
                self.table["a"][i, self.before] = wrong
                with self.assertRaises(ValueError):
                    witness(self.before, i, self.table)

    def test_complete_replay_checks_both_policy_and_result(self):
        for i, b in enumerate((self.board, self.board.mirror())):
            start = dict(fen=b.fen(), wdl=2)
            game = dict(**start, line=["g3g2" if i else "g6g7"],
                        result="0-1" if i else "1-0", reason="CHECKMATE")
            args = [game], [start], {self.before: 42}, {42}, self.table
            info = verify(*args)
            self.assertEqual(info["training_visits"], [True])
            self.assertEqual(info["verified_queen_moves"], 1)
            self.assertEqual(info["outcomes"], [True])
            game["reason"] = "STALEMATE"
            with self.assertRaises(ValueError):
                verify(*args)
            game["reason"] = "CHECKMATE"
            self.table["action"][i, self.before] = self.before
            with self.assertRaises(ValueError):
                verify(*args)


if __name__ == "__main__":
    unittest.main()
