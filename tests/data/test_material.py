import json
import unittest

import chess
import numpy as np

from gep.board import encode_fen
from gep.data.prepare import WIDTH, build, material_mask, parse, validate_inputs


KNIGHTS = "1nnnk3/n1nnnnnn/1n1nnnn1/8/8/2NNNNN1/1NNNNNNN/NN1NK3 w - -"
BISHOPS = "4k3/8/8/8/8/B7/PPPPPPPP/2B1K3 w - -"
MIXED = "4k3/8/8/8/8/7N/PPPPPPP1/1N1QK1NQ w - -"


class MaterialTests(unittest.TestCase):
    def test_fresh_peer_and_scored_inputs_filter_before_label_alignment(self):
        for fen in (KNIGHTS, BISHOPS, MIXED):
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                self.assertTrue(board.is_valid())
                self.assertEqual(parse(fen, False), "impossible_material")
                pv = dict(line=next(iter(board.legal_moves)).uci(), cp=0)
                record = dict(fen=fen, evals=[dict(depth=18, knodes=250, pvs=[pv])])
                self.assertEqual(parse(json.dumps(record), True), "impossible_material")
        _, counts = build([KNIGHTS, BISHOPS, MIXED, chess.STARTING_FEN], supervised=False)
        self.assertEqual(counts, {"kept": 1, "impossible_material": 3})

    def test_archive_mask_matches_parser_for_either_side_and_exact_budget(self):
        boards, expected = [], []
        for fen, keep in (
            (chess.STARTING_FEN, True),
            (KNIGHTS, False),
            (BISHOPS, False),
            (BISHOPS.replace("PPPPPPPP", "PPPPPPP1"), True),
            (MIXED, False),
            (MIXED.replace("PPPPPPP1", "PPPPPP2"), True),
        ):
            for board in (chess.Board(fen), chess.Board(fen).mirror()):
                for turn in (chess.WHITE, chess.BLACK):
                    board.turn = turn
                    self.assertTrue(board.is_valid())
                    self.assertEqual(isinstance(parse(board.fen(), False), tuple), keep)
                    boards.append(encode_fen(board.fen())[0])
                    expected.append(keep)
        np.testing.assert_array_equal(material_mask(np.stack(boards)), expected)

    def test_historical_archive_can_still_be_loaded(self):
        x = encode_fen(KNIGHTS)[0][None]
        moves = np.zeros((1, WIDTH, 2), dtype=np.uint8)
        moves[0, 0] = [chess.A1, chess.B3]
        legal = validate_inputs(x, np.zeros((1, 2), np.uint8), moves, np.array([1], np.uint8))
        self.assertTrue(legal[0, 0])
        self.assertFalse(material_mask(x)[0])
