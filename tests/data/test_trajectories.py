import unittest

import chess
import numpy as np

from benchmarks.data.trajectories import encode, pack
from gep.board import encode_boards


MATE = "f2f3 e7e5 g2g4 d8h4".split()
CYCLE = "g1f3 g8f6 f3g1 f6g8".split()


class TrajectoryTests(unittest.TestCase):
    def test_mover_coordinates_order_and_padding(self):
        board = chess.Board("4k3/8/8/8/8/8/1p6/R3K3 b - - 0 1")
        mate = chess.Board()
        for uci in MATE:
            mate.push_uci(uci)
        boards = [chess.Board(), board, mate]
        data, moves = encode(boards)
        x, aux, _ = encode_boards(boards)
        np.testing.assert_array_equal(data["x"], x)
        np.testing.assert_array_equal(data["aux"], aux)
        self.assertEqual(data["m"].shape, (3, 20, 3))
        self.assertEqual(moves, [list(b.legal_moves) for b in boards])
        for i, row in enumerate(moves):
            np.testing.assert_array_equal(data["legal"][i], np.arange(20) < len(row))
            self.assertFalse(data["m"][i, len(row):].any())
        for piece, code in zip("nbrq", (2, 3, 4, 5), strict=True):
            slot = moves[1].index(chess.Move.from_uci("b2a1" + piece))
            np.testing.assert_array_equal(data["m"][1, slot], [chess.B7, chess.A8, code])

    def test_history_counts_current_position_and_clips(self):
        twice = chess.Board()
        for uci in CYCLE:
            twice.push_uci(uci)
        board = chess.Board()
        board.halfmove_clock = 89
        for uci in CYCLE * 3:
            board.push_uci(uci)
        data, _ = encode([chess.Board(), twice, board])
        np.testing.assert_allclose(data["history"], [[0, 0], [.04, .5], [1, 1]])
        self.assertEqual(board.move_stack, [chess.Move.from_uci(u) for u in CYCLE * 3])

    def test_game_labels_include_last_decision_and_opening_history(self):
        games = [dict(line=MATE, opening_plies=1, result="0-1"),
                 dict(line=CYCLE + CYCLE[:3], opening_plies=4, result="1/2-1/2")]
        data = pack(games)
        for name, array in data.items():
            expected = {"legal": bool, "history": np.float32}.get(name, np.int32)
            self.assertEqual(array.dtype, expected, name)
        np.testing.assert_array_equal(data["game"], [0, 0, 0, 1, 1, 1])
        np.testing.assert_array_equal(data["ply"], [1, 2, 3, 4, 5, 6])
        np.testing.assert_array_equal(data["outcome"], [2, 0, 2, 1, 1, 1])
        np.testing.assert_allclose(data["history"][3:], [[.04, .5], [.05, .5], [.06, .5]])
        self.assertTrue(data["legal"][np.arange(6), data["action"]].all())
        np.testing.assert_array_equal(data["m"][2, data["action"][2]], [chess.D1, chess.H5, 0])

    def test_default_opening_and_played_underpromotions(self):
        line = ("g2g4 b7b5 g4g5 b5b4 g5g6 b4b3 g6h7 b3a2 h7g8n a2b1n "
                "g8h6 b1a3 h6g8 a3b1 g8h6 b1a3 h6g8").split()
        data = pack([dict(line=line, result="1/2-1/2")])
        np.testing.assert_array_equal(data["ply"], np.arange(8, len(line)))
        np.testing.assert_array_equal(data["m"][[0, 1], data["action"][:2]],
                                      [[chess.H7, chess.G8, 2], [chess.A7, chess.B8, 2]])

    def test_reject_bad_lines_and_results(self):
        for line, result in [(MATE[:-1], "0-1"), (MATE, "1-0"), (CYCLE * 2, "1/2-1/2"),
                             (["0000"] + MATE, "0-1"), (["e2e5"] + MATE, "0-1")]:
            with self.subTest(line=line, result=result), self.assertRaises(ValueError):
                pack([dict(line=line, result=result, opening_plies=1)])
