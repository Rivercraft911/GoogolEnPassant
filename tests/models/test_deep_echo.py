import unittest

import chess
import mlx.core as mx
import numpy as np

from benchmarks.models.deep_echo import build
from gep.board import encode_boards
from gep.models.backbone import count_params


class DeepEchoTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        x, aux, _ = encode_boards([chess.Board()])
        self.inputs = [mx.array(x), mx.array(aux), mx.array([[[12, 28], [6, 21], [0, 0]]]),
                       mx.array([[True, True, False]])]

    def test_optional_memory_starts_silent(self):
        for name, size, layers in (("deep56", 462265, 14), ("shared80", 465225, 7)):
            with self.subTest(name=name):
                mx.random.seed(37)
                plain = build(name)
                mx.random.seed(37)
                traced = build(name + "_trace")
                self.assertEqual(count_params(plain), size)
                self.assertEqual(count_params(traced), size + 38)
                self.assertLess(count_params(traced) * 2, 942057)
                self.assertEqual(len(traced.blocks), layers)
                self.assertEqual(traced.depth, 14)
                # Residual outputs start at zero. Supply two nonzero updates so
                # the second block has something to read from the first.
                for player in (plain, traced):
                    for block in player.blocks[:2]:
                        block.proj.weight = 0.2 * mx.eye(player.cfg.dim)
                a, b = plain(*self.inputs), traced(*self.inputs)
                for left, right in zip(a, b, strict=True):
                    np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
                self.assertLess(float(b[0][0, 2]), -1e8)
                self.assertTrue(np.isfinite(np.asarray(b[0][0, :2])).all())
                traced.read = mx.full((13,), 0.5)
                scores = traced(*self.inputs)[0]
                self.assertGreater(float(mx.max(mx.abs(b[0] - scores))), 0)

    def test_depth_matched_tied_control(self):
        control = build("shared56")
        self.assertEqual(control.depth, 14)
        self.assertEqual(count_params(control), 249605)
        self.assertEqual(control(*self.inputs)[0].shape, (1, 3))
