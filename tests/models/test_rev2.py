"""Check the move feedback loop and its matched controls on CPU."""

import unittest

import chess
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

with mx.stream(mx.cpu):
    from benchmarks.models.echo2 import Echo2
    from benchmarks.models.rev2 import _pool, build
    from benchmarks.models.widen import make_large
    from gep.board import encode_boards
    from gep.models.backbone import count_params
    from gep.models.echo import EchoModel
    from gep.training.scale_core import compute_weights, policy_loss


class Rev2Tests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(6201)
        x, aux, _ = encode_boards([chess.Board(), chess.Board()])
        self.board = mx.array(x), mx.array(aux)
        self.moves = mx.array([[[12, 28], [12, 20], [6, 21], [-20, 999]],
                               [[11, 27], [6, 21], [1, 18], [10, 18]]])
        self.legal = mx.array([[True, True, True, False], [True] * 4])
        self.batch = *self.board, self.moves, self.legal

    def test_common_weights_and_budget(self):
        for size, base in (("blunder", 469142), ("book", 982214), ("holyhell", 9882134)):
            mx.random.seed(6201)
            parent = EchoModel() if size == "blunder" else make_large("echo", size)
            common = tree_flatten(parent.parameters())
            for variant in ("echo", "centered", "feedback", "repeat"):
                with self.subTest(size=size, variant=variant):
                    mx.random.seed(6201)
                    model = build(size, variant)
                    extra = {"feedback": 8 * (64 + parent.cfg.dim), "centered": 256}
                    self.assertEqual(count_params(model), base + extra.get(variant, 0))
                    self.assertEqual(model.passes, 3 if variant == "repeat" else 2)
                    actual = dict(tree_flatten(model.parameters()))
                    same = [mx.array_equal(actual[k], v) for k, v in common]
                    self.assertTrue(mx.stack(same).all().item())
                    del actual, model
        with self.assertRaises(ValueError):
            build("wide", "echo")
        with self.assertRaises(ValueError):
            build("blunder", "once")

    def test_pool_routes_and_masks_messages(self):
        hidden = mx.random.normal((2, 4, 32))
        logits = mx.array([[0., 0., 0., 100.], [0., 1., 2., 3.]])
        got = _pool(hidden, logits, self.moves, self.legal)
        expected = np.zeros((2, 64, 64))
        for i, n in enumerate((3, 4)):
            weights = np.asarray(mx.softmax(logits[i, :n]))
            for j, (a, b) in enumerate(np.asarray(self.moves[i, :n])):
                message = weights[j] * np.asarray(hidden[i, j])
                expected[i, a, :32] += message
                expected[i, b, 32:] += message
        np.testing.assert_allclose(got, expected, atol=1e-6)
        empty = _pool(hidden, logits, self.moves, mx.zeros_like(self.legal))
        np.testing.assert_array_equal(empty, np.zeros_like(expected))
        dh, dl = mx.grad(lambda h, l: _pool(h, l, self.moves, self.legal).sum(),
                         argnums=(0, 1))(hidden, logits)
        np.testing.assert_array_equal(dl, np.zeros(logits.shape))
        np.testing.assert_array_equal(dh[0, 3], np.zeros(32))
        np.testing.assert_allclose(dh[0, 0], np.full(32, 2/3), atol=1e-6)

    def test_parity_with_active_blocks_and_nonzero_comparison(self):
        parent = EchoModel()
        for block in parent.blocks:
            block.proj.weight = .02 * mx.random.normal(block.proj.weight.shape)
        comparison = Echo2(centered=True)
        comparison.update(parent.parameters())
        comparison.pair = mx.random.normal((16, 16))
        for precision in ("fp32", "bf16"):
            comparison.update(compute_weights(comparison.parameters(), precision))
            parent.update(compute_weights(parent.parameters(), precision))
            for variant in ("echo", "centered", "feedback", "repeat"):
                with self.subTest(precision=precision, variant=variant):
                    parent.passes = 3 if variant == "repeat" else 2
                    ref = comparison if variant == "centered" else parent
                    model = build("blunder", variant)
                    model.update(ref.parameters())
                    for want, got in zip(ref(*self.batch), model(*self.batch), strict=True):
                        np.testing.assert_array_equal(got, want)

    def test_active_feedback_reload_order_and_disabled_path(self):
        model = build("book", "feedback")
        baseline = model(*self.batch)
        model.feedback_up.weight = mx.random.normal(model.feedback_up.weight.shape)
        logits, value, reply = model(*self.batch)
        self.assertGreater(mx.abs(logits - baseline[0]).max().item(), 1e-5)
        self.assertGreater(mx.abs(value - baseline[1]).max().item(), 1e-5)
        self.assertEqual(logits[0, -1].item(), -1e9)
        for got, want in zip(model(*self.batch, feedback=False), baseline, strict=True):
            np.testing.assert_array_equal(got, want)
        clone = build("book", "feedback")
        clone.load_weights(tree_flatten(model.parameters()), strict=True)
        order = mx.array([3, 1, 2, 0])
        scores, v, r = clone(*self.board, self.moves[:, order], self.legal[:, order])
        np.testing.assert_allclose(scores, logits[:, order], atol=1e-6)
        np.testing.assert_allclose(v, value, atol=1e-6)
        np.testing.assert_allclose(r, reply[:, order], atol=1e-6)

    def test_compiled_gradients(self):
        model = build("blunder", "feedback")
        targets = mx.array([[1., 0., 0., 0.], [0., 0., .5, .5]])

        def loss(net):
            return policy_loss(net, *self.batch, targets, mx.array([.3, .7]), full=False)

        calculate = nn.value_and_grad(model, loss)

        @mx.compile
        def gradients(master):
            model.update(compute_weights(master, "bf16"))
            return calculate(model)

        params = model.parameters()
        for active in (False, True):
            if active:
                params["feedback_up"]["weight"] = .1 * mx.random.normal((96, 8))
            (total, _), grads = gradients(params)
            self.assertTrue(mx.isfinite(total).item())
            self.assertTrue(mx.stack([mx.isfinite(g).all() for _, g in tree_flatten(grads)]).all().item())
            for name in ("feedback_up", "feedback_down"):
                grad = grads[name]["weight"]
                self.assertEqual(grad.dtype, mx.float32)
                self.assertEqual(mx.any(grad != 0).item(), active or name == "feedback_up")
