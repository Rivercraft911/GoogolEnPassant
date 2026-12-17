"""Hinge must start like a single pass and learn to revisit the middle blocks."""

import unittest

import chess
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from benchmarks.models.hinge import HingeEcho
from gep.board import encode_fen
from gep.models.backbone import count_params
from gep.models.echo import EchoModel


class HingeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(2701)
        pieces, castle, ep, _ = encode_fen(chess.STARTING_FEN)
        self.inputs = (mx.array(pieces[None], mx.int32), mx.array([[castle, ep]]),
                       mx.array([[[12, 28], [6, 21], [900, 900]]]),
                       mx.array([[True, True, False]]))
        self.once = EchoModel()
        self.once.passes = 1
        # Fresh residual projections are zero. Activate both branches so a
        # different order or choice of repeated layers affects predictions.
        for block in self.once.blocks:
            for layer in (block.proj, block.down):
                layer.weight = mx.random.normal(layer.weight.shape) * .03
        self.hinge = HingeEcho()
        self.hinge.update(self.once.parameters())

    def test_gate_endpoints(self):
        self.assertEqual(count_params(self.hinge), 469238)
        reference = self.once(*self.inputs)
        for got, want in zip(self.hinge(*self.inputs), reference, strict=True):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

        # With the gate saturated at one, the sequence must be A B C B C D.
        a, b, c, d = self.once.blocks
        self.once.blocks = [a, b, c, b, c, d]
        self.hinge.revisit = mx.full((96,), 20.)
        full = self.hinge(*self.inputs)
        self.assertGreater(float(mx.max(mx.abs(full[0] - reference[0]))), 1e-4)
        for got, want in zip(full, self.once(*self.inputs), strict=True):
            np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=1e-5, rtol=1e-5)

    def test_gate_learns_while_common_gradients_match_one_pass(self):
        def loss(model):
            scores, value, _ = model(*self.inputs)
            return scores[0, 1] - scores[0, 0] + .5 * value[0]

        def gradients(model):
            _, grads = nn.value_and_grad(model, loss)(model)
            mx.eval(grads)
            return dict(tree_flatten(grads))

        actual = gradients(self.hinge)
        gate = np.asarray(actual.pop("revisit"))
        self.assertTrue(np.isfinite(gate).all())
        self.assertGreater(np.linalg.norm(gate), 1e-5)
        for name, want in gradients(self.once).items():
            np.testing.assert_array_equal(np.asarray(actual.pop(name)), np.asarray(want))
        self.assertFalse(actual)
