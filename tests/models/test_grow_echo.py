"""Check the expanded player's predictions and first backward pass on CPU."""

import unittest

import chess
import mlx.core as mx
import mlx.nn as nn
import numpy as np

from benchmarks.models.grow_echo import grow
from benchmarks.models.scale_family import build
from gep.board import encode_fen
from gep.models.backbone import count_params


class GrowEchoTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(2601)
        p, castle, ep, _ = encode_fen(chess.STARTING_FEN)
        self.inputs = (mx.array(p[None], mx.int32), mx.array([[castle, ep]]),
                       mx.array([[[12, 28], [6, 21], [900, 900]]]),
                       mx.array([[True, True, False]]))
        self.parent = build("echo")
        # Activate both residual branches so a missing pass or a scrambled
        # attention head would affect the predictions.
        for block in self.parent.blocks:
            for layer in (block.proj, block.down):
                layer.weight = mx.random.normal(layer.weight.shape) * 0.03

    def test_preserves_policy_value_and_reply(self):
        reference = self.parent(*self.inputs)
        model = grow(self.parent)
        self.assertEqual(count_params(model), 9440942)
        self.assertEqual(model.passes, 1)
        self.assertEqual(len({id(b) for b in model.blocks}), 11)
        for got, want in zip(model(*self.inputs), reference, strict=True):
            np.testing.assert_allclose(np.asarray(got), np.asarray(want),
                                       rtol=1e-5, atol=1e-5)
        self.assertEqual(count_params(self.parent), 469142)

    def test_asymmetric_gradients_and_new_blocks(self):
        model = grow(self.parent)

        def loss(net):
            scores, value, _ = net(*self.inputs)
            return scores[0, 0] - scores[0, 1] + 0.1 * value[0]

        _, grads = nn.value_and_grad(model, loss)(model)
        mx.eval(grads)
        for i, block in enumerate(grads["blocks"]):
            with self.subTest(block=i):
                qkv = np.asarray(block["qkv"]["weight"])
                if i < 8:
                    # Compare corresponding output channels across head copies.
                    copies = qkv.reshape(-1, 3, 24, 288)
                    size = np.linalg.norm(copies)
                    self.assertGreater(size, 0)
                    for a, b in ((0, 1), (0, 2), (1, 2)):
                        gap = np.linalg.norm(copies[:, a] - copies[:, b])
                        self.assertGreater(gap, 0.001 * size)
                else:
                    # At identity, only the residual outputs can learn first.
                    self.assertEqual(np.count_nonzero(qkv), 0)
                    for name in ("proj", "down"):
                        grad = np.asarray(block[name]["weight"])
                        self.assertGreater(np.linalg.norm(grad), 0)

    def test_rejects_incompatible_parents(self):
        for source in (object(), build("once"), build("untied")):
            with self.assertRaises(ValueError):
                grow(source)
        proj = self.parent.blocks[0].proj
        proj.weight = proj.weight.astype(mx.bfloat16)
        with self.assertRaisesRegex(ValueError, "FP32"):
            grow(self.parent)
