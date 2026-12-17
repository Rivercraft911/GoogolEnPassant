from pathlib import Path
import sys
import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from gep.scale_core import ARCH, compute_weights

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    from split_qkv import PLAYERS
finally:
    sys.path.pop(0)


class SplitTests(unittest.TestCase):
    def test_matched_forward_and_gradients(self):
        self.enterContext(mx.stream(mx.cpu))
        pieces = mx.arange(128).reshape(2, 64) % 13
        aux = mx.array([[1, 0], [2, 1]])
        moves = mx.array([[[0, 1], [1, 17], [1, 9]], [[3, 20], [16, 24], [0, 0]]])
        legal = mx.array([[True, True, True], [True, True, False]])

        def loss(model):
            z, value, reply = model(pieces, aux, moves, legal)
            return (z[:, :2].sum() + value.sum() + reply.mean()), (z, value, reply)

        for name, cls in PLAYERS.items():
            self.assertNotIn(name, ARCH)
            mx.random.seed(214)
            base = ARCH[name.removesuffix("-split")]()
            # The normal initialization zeros both residual outputs. Give
            # attention a real gradient so a broken split cannot trivially pass.
            for b in base.blocks:
                for layer in (b.proj, b.down):
                    layer.weight = .02 * mx.random.normal(layer.weight.shape)
            weights = base.parameters()
            for precision in ("fp32", "bf16"):
                with self.subTest(name=name, precision=precision):
                    a, b = type(base)(), cls()
                    self.assertEqual(a.passes, b.passes)
                    self.assertEqual([k for k, _ in tree_flatten(a.parameters())],
                                     [k for k, _ in tree_flatten(b.parameters())])
                    outputs = []
                    for model in (a, b):
                        model.update(compute_weights(weights, precision))
                        (_, results), grad = nn.value_and_grad(model, loss)(model)
                        mx.eval(results, grad)
                        flat = dict(tree_flatten(grad))
                        self.assertGreater(float(mx.abs(flat["blocks.0.qkv.weight"]).max()), 0.)
                        outputs.append(list(results) + [flat[k] for k in sorted(flat)])
                    for u, v in zip(*outputs, strict=True):
                        np.testing.assert_allclose(np.asarray(u.astype(mx.float32)),
                                                   np.asarray(v.astype(mx.float32)),
                                                   rtol=1e-5, atol=1e-6)
