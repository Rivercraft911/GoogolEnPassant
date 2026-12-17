"""Regression checks for the short matched-order experiments."""
import json
from pathlib import Path
import tempfile
import unittest

import chess
import mlx.core as mx
import numpy as np

from benchmarks.training.scale_screen import evaluate, trial
from gep.board import encode_fen


class ScaleScreenTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        pieces, castle, ep, _ = encode_fen(chess.STARTING_FEN)
        self.data = [mx.array(np.tile(pieces, (4, 1)), mx.int32),
                     mx.array([[castle, ep]] * 4),
                     mx.array([[[12, 28], [6, 21], [11, 27], [0, 0]]] * 4),
                     mx.array([[True, True, True, False]] * 4),
                     mx.array([[.5, .5, 0., 0.]] * 4), mx.full((4,), .5)]
        self.scores = np.array([[.5, .5, -1, -1]] * 4)

    def test_unscored_moves_are_misses_and_legal_in_loss(self):
        class Fixed:
            def eval(self):
                pass

            def __call__(self, *args):
                return mx.array([[0., 1., 0., -1e9], [0., 1., 2., -1e9]]), None, None

        stats, raw = evaluate(Fixed(), self.data, self.scores, 2)
        self.assertEqual(stats["hits"], 2)
        self.assertEqual(stats["unscored"], 2)
        np.testing.assert_array_equal(raw["hit"], [True, False, True, False])
        self.assertAlmostEqual(raw["loss"][1], np.log(1 + np.exp(1) + np.exp(2)) - .5)

    def test_staged_switch_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ("staged", 2601, self.data, self.data, self.scores, 1, Path(tmp), {})
            trial(*args)
            record = json.loads((Path(tmp) / "staged-2601.json").read_text())
            self.assertEqual(record["steps"], 4)
            with np.load(Path(tmp) / "staged-2601.npz") as data:
                self.assertEqual(data["metrics"].shape, (4, 2))
            with self.assertRaises(FileExistsError):
                trial(*args)
