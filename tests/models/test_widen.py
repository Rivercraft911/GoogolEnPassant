"""CPU checks on one position. No training or checkpoint data required."""

import unittest

import chess
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

with mx.stream(mx.cpu):
    from benchmarks.models.scale_family import build
    from gep.board import encode_fen
    from gep.models.backbone import count_params
    from gep.training.scale_core import compute_weights
    from benchmarks.models.widen import NAMES, SIZES, make_large


class LargeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(2701)
        pieces, castle, ep, _ = encode_fen(chess.STARTING_FEN)
        self.inputs = (mx.array(pieces[None], mx.int32), mx.array([[castle, ep]]),
                       mx.array([[[12, 28], [6, 21], [900, 900]]]),
                       mx.array([[True, True, False]]))

    def test_seed_and_size(self):
        self.assertEqual(set(NAMES), {"once", "echo", "staged", "hinge", "streams"})
        self.assertEqual(set(SIZES), {"book", "holyhell"})
        for size, base in (("book", 982214), ("holyhell", 9882134)):
            mx.random.seed(2701)
            ref = build("wide") if size == "book" else make_large("once", size)
            common = dict(tree_flatten(ref.parameters()))
            for name in NAMES:
                with self.subTest(size=size, name=name):
                    mx.random.seed(2701)
                    net = make_large(name, size)
                    extra = {"hinge": net.cfg.dim, "streams": 20}.get(name, 0)
                    self.assertEqual(count_params(net), base + extra)
                    self.assertEqual(len(net.blocks), 4)
                    self.assertEqual(net.passes, 1 if name in ("hinge", "once") else 2)
                    self.assertEqual(net.cfg.dim // net.cfg.heads, 24)
                    actual = dict(tree_flatten(net.parameters()))
                    same = [mx.array_equal(actual[k], x) for k, x in common.items()]
                    self.assertTrue(mx.stack(same).all().item())
                    del actual, net

    def activated(self, size):
        net = make_large("once", size)
        for block in net.blocks:
            for layer in (block.proj, block.down):
                layer.weight = mx.random.normal(layer.weight.shape) * .02
        mx.eval(net.parameters())
        return net

    def test_common_outputs_and_staged_reload(self):
        for size in SIZES:
            once = self.activated(size)
            core = tree_flatten(once.parameters())
            for precision in ("fp32", "bf16"):
                once.update(compute_weights(dict(once.parameters()), precision))
                once.passes = 1
                single = once(*self.inputs)
                once.passes = 2
                double = once(*self.inputs)
                self.assertGreater(float(mx.max(mx.abs(single[0] - double[0]))), 1e-5)
                for name in ("staged", "echo", "streams", "hinge"):
                    with self.subTest(size=size, precision=precision, name=name):
                        net = make_large(name, size)
                        net.load_weights(core, strict=name in ("staged", "echo"))
                        net.update(compute_weights(net.parameters(), precision))
                        outputs = net(*self.inputs)
                        self.assertLess(float(outputs[0][0, 2]), -1e8)
                        self.assertEqual(outputs[2].shape, (1, 3, 2, 64))
                        expected = single if name == "hinge" else double
                        for got, want in zip(outputs, expected, strict=True):
                            self.assertTrue(mx.isfinite(got).all().item())
                            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
                        del net, outputs

    def test_extra_parameters_have_gradients(self):
        def loss(model):
            scores, value, _ = model(*self.inputs)
            return scores[0, 1] - scores[0, 0] + .5 * value[0]

        for size in SIZES:
            once = self.activated(size)
            for name, key in (("hinge", "revisit"), ("streams", "read_mix")):
                with self.subTest(size=size, name=name):
                    model = make_large(name, size)
                    model.update(once.parameters())
                    _, grads = nn.value_and_grad(model, loss)(model)
                    gate = np.asarray(grads[key])
                    self.assertTrue(np.isfinite(gate).all())
                    self.assertGreater(np.linalg.norm(gate), 1e-6)
                    del grads, model

    def test_invalid(self):
        for name, size in (("stream", "book"), ("echo", "holy"), ("book", "hinge")):
            with self.assertRaises(ValueError):
                make_large(name, size)
