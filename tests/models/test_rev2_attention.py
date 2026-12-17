"""Check shared per-head logits against an explicit zero-value attention entry."""

import unittest
from unittest.mock import patch

import chess
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

with mx.stream(mx.cpu):
    from benchmarks.models.rev2 import build
    from benchmarks.models.rev2_attention import build_attention
    from gep.board import encode_boards
    from gep.models.backbone import count_params
    from gep.training.scale_core import compute_weights, policy_loss


def _explicit(q, k, v, *, scale, mask, sinks):
    logits = (q * scale) @ k.swapaxes(-1, -2) + mask
    extra = mx.broadcast_to(sinks[None, :, None, None], (*logits.shape[:-1], 1))
    weights = mx.softmax(mx.concatenate([logits, extra], -1), axis=-1)
    return weights @ mx.concatenate([v, mx.zeros_like(v[:, :, :1])], axis=2)


class SinkTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(6202)
        x, aux, _ = encode_boards([chess.Board()])
        self.batch = (mx.array(x), mx.array(aux), mx.array([[[12, 28], [6, 21], [-1, 900]]]),
                      mx.array([[True, True, False]]))

    def test_initialization_and_counts(self):
        for size, heads in (("blunder", 4), ("book", 6), ("holyhell", 20)):
            mx.random.seed(6202)
            parent = build(size, "echo")
            for variant in ("sink", "fixed_sink"):
                with self.subTest(size=size, variant=variant):
                    mx.random.seed(6202)
                    model = build_attention(size, variant)
                    params = dict(tree_flatten(model.parameters()))
                    same = [mx.array_equal(params[k], v) for k, v in tree_flatten(parent.parameters())]
                    self.assertTrue(mx.stack(same).all().item())
                    extra = count_params(model) - count_params(parent)
                    if variant == "sink":
                        self.assertEqual(extra, 4 * heads)
                        np.testing.assert_array_equal(params["experiment_sink"], np.zeros((4, heads)))
                    else:
                        self.assertEqual(extra, 0)
                        self.assertNotIn("experiment_sink", params)
        with self.assertRaises(ValueError):
            build_attention("wide", "sink")
        with self.assertRaises(ValueError):
            build_attention("book", "echo")

    @staticmethod
    def active():
        model = build_attention("blunder", "sink")
        # Fresh Echo blocks initially suppress their attention residual.
        for block in model.blocks:
            block.proj.weight = .03 * mx.random.normal(block.proj.weight.shape)
        return model

    def test_fixed_control_and_both_passes(self):
        model = self.active()
        fixed = build_attention("blunder", "fixed_sink")
        parent = build("blunder", "echo")
        shared = model.parameters()
        shared.pop("experiment_sink")
        parent.update(shared)
        fixed.update(shared)
        for precision in ("fp32", "bf16"):
            with self.subTest(precision=precision):
                for net in (model, fixed, parent):
                    net.update(compute_weights(net.parameters(), precision))
                scores, value, reply = fixed(*self.batch)
                for a, b in zip((scores, value, reply), model(*self.batch), strict=True):
                    np.testing.assert_array_equal(a, b)
                self.assertEqual(scores[0, 2].item(), -1e9)
                self.assertGreater(mx.abs(scores - parent(*self.batch)[0]).max().item(), 1e-6)

    def loss(self, net):
        return policy_loss(net, *self.batch, mx.array([[.7, .3, 0.]]), mx.array([.6]), full=False)[0]

    def test_forward_and_gradient_against_explicit_entry(self):
        model = self.active()
        model.experiment_sink = mx.arange(16, dtype=mx.float32).reshape(4, 4) * .5 - 2.
        calculate = nn.value_and_grad(model, self.loss)
        scores = model(*self.batch)
        loss, grads = calculate(model)
        with patch.object(mx.fast, "scaled_dot_product_attention", side_effect=_explicit) as attention:
            reference = model(*self.batch)
            self.assertEqual(attention.call_count, 8)
            for i, call in enumerate(attention.call_args_list):
                np.testing.assert_array_equal(call.kwargs["sinks"], model.experiment_sink[i % 4])
            expected, manual = calculate(model)
        for got, want in zip(scores, reference, strict=True):
            np.testing.assert_allclose(got, want, atol=2e-6)
        np.testing.assert_allclose(loss, expected, atol=2e-6)
        for path in ("experiment_sink", "blocks.0.qkv.weight", "templates.weight"):
            np.testing.assert_allclose(dict(tree_flatten(grads))[path],
                                       dict(tree_flatten(manual))[path], atol=1e-7, rtol=1e-4)

    def test_compiled_bf16_gradients(self):
        model = self.active()
        calculate = nn.value_and_grad(model, self.loss)

        @mx.compile
        def gradients(master):
            model.update(compute_weights(master, "bf16"))
            return calculate(model)

        loss, grads = gradients(model.parameters())
        self.assertTrue(mx.isfinite(loss).item())
        self.assertEqual(grads["experiment_sink"].dtype, mx.float32)
        self.assertTrue(mx.all(grads["experiment_sink"] != 0).item())
        self.assertTrue(mx.stack([mx.isfinite(g).all() for _, g in tree_flatten(grads)]).all().item())
