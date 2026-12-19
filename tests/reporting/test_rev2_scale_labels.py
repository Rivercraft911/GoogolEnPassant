import unittest
from unittest.mock import patch

import chess
import numpy as np

from benchmarks.reporting import rev2_scale_labels as study
from gep.board import encode_fen


class LabelAudit(unittest.TestCase):
    def test_mover_coordinates(self):
        for fen in (chess.STARTING_FEN, "r3k2r/8/8/8/8/8/8/R3K2R b Qk - 0 1",
                    "2k5/8/8/8/3pP3/8/8/4K3 b - e3 0 1"):
            board = chess.Board(fen)
            x, c, e, flip = encode_fen(board.fen())
            new = study.rebuild(x, (c, e))
            oriented = board.mirror() if flip else board
            self.assertEqual(new.fen(), oriented.fen())
        with self.assertRaisesRegex(ValueError, "round-trip"):
            study.rebuild(x, (c, 1))

    def test_independent_legal_set_and_probability_order(self):
        board = chess.Board()
        x, c, e, _ = encode_fen(board.fen())
        pairs = [(m.from_square, m.to_square) for m in board.legal_moves][::-1]
        moves = np.array([pairs+[(0, 0)]], np.uint8)
        legal = np.arange(moves.shape[1])[None] < len(pairs)
        logits = np.full((1, 4096), -np.inf)
        for i, (a, b) in enumerate(pairs):
            logits[0, 64*a+b] = i
        ref = np.exp(np.arange(len(pairs)))
        labels = np.array([list(ref / ref.sum())+[0.]])
        args = None, x[None], np.array([[c, e]]), moves, legal
        with patch.object(study, "predict", return_value=(logits, [False])):
            result = study.sample(*args, labels)
            self.assertEqual(result["legal"], len(pairs))
            self.assertEqual(result["flips"], 0)
            with self.assertRaisesRegex(ValueError, "probability"):
                study.sample(*args, labels[:, ::-1])
            moves[0, 0] = moves[0, 1]
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                study.sample(*args, labels)
            moves[0, 0] = (0, 63)
            with self.assertRaisesRegex(ValueError, "Different legal"):
                study.sample(*args, labels)

    def test_missing_known_and_tied(self):
        s = np.array([[-1., .6], [.5, .8], [.5, .5], [.5, .51]])
        a = np.array([[.6, .4], [.6, .4], [.6, .4], [.9, .1]])
        b = np.array([[.48, .52], [.48, .52], [.58, .42], [.8, .2]])
        late = np.array([True, False, True, False])
        result = study.counts(s, a, b, late)
        self.assertEqual(result["late"]["teacher_best"], 1)
        self.assertEqual(result["late"]["blend_best"], 2)
        self.assertEqual(result["late"]["missing_changed"], 1)
        self.assertEqual(result["late"]["known_gap_changed"], 0)
        self.assertEqual(result["other"]["below"], 2)
        self.assertEqual(result["other"]["known_gap_changed"], 1)
        self.assertEqual(result["other"]["changed"], 1)
        b[2] = [.4, .6]
        with self.assertRaisesRegex(ValueError, "higher archive"):
            study.counts(s, a, b, late)
        a[2] = [.49999999, .50000001]
        b[2] = [.5, .5]
        self.assertEqual(study.counts(s, a, b, late)["late"]["tie_changed"], 1)
