from pathlib import Path
import sys
import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from gep.echo import EchoModel
from gep.model import count_params
from gep.scale_core import compute_weights, policy_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    from echo_pass import PassEcho
finally:
    sys.path.pop(0)


class PassEchoTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(701)
        self.echo = EchoModel()
        # Fresh Echo blocks have zero residual projections. Make both paths
        # active, as in a warm start, before checking gradients and effects.
        for block in self.echo.blocks:
            for layer in (block.proj, block.down):
                layer.weight = .02 * mx.random.normal(layer.weight.shape)
        self.echo.eval()
        self.net = PassEcho.from_echo(self.echo)
        self.batch = (mx.random.randint(0, 13, (3, 64)),
                      mx.array([[0, 0], [15, 0], [0, 3]]),
                      mx.random.randint(0, 64, (3, 12, 2)),
                      mx.arange(12)[None] < mx.array([[12], [4], [8]]))

    def test_parameter_budget_and_warm_start(self):
        self.assertEqual(count_params(self.net), 470678)
        self.assertLessEqual(count_params(self.net), 471028)
        self.assertFalse(self.net.training)
        parent = dict(tree_flatten(self.echo.parameters()))
        child = dict(tree_flatten(self.net.parameters()))
        extra = child.keys() - parent.keys()
        self.assertEqual(len(extra), 16)
        for name in extra:
            self.assertIn(".pass2_", name)
            self.assertEqual(child[name].shape, (96,))
            np.testing.assert_array_equal(child[name], np.zeros(96))
        for name, value in parent.items():
            np.testing.assert_array_equal(child[name], value)
        with self.assertRaises(ValueError):
            PassEcho.from_echo(self.net)

    def test_exact_parity_and_precision(self):
        for precision in ("fp32", "bf16"):
            for model in (self.net, self.echo):
                model.update(compute_weights(model.parameters(), precision))
            expected = mx.bfloat16 if precision == "bf16" else mx.float32
            for block in self.net.blocks:
                self.assertEqual(block.pass2_attn_gain.dtype, expected)
                self.assertEqual(block.pass2_mlp_bias.dtype, expected)
            self.assertEqual(self.net.pq.weight.dtype, mx.float32)
            for refine in (True, False):
                a = self.echo(*self.batch, refine=refine)
                b = self.net(*self.batch, refine=refine)
                for old, new in zip(a, b, strict=True):
                    np.testing.assert_array_equal(old, new)

    def test_second_pass_only_and_no_state_bleed(self):
        original = self.echo(*self.batch)
        self.net.train()
        self.net.blocks[0].pass2_attn_gain = mx.random.normal((96,))
        self.net.blocks[3].pass2_mlp_bias = mx.random.normal((96,))
        changed = self.net(*self.batch)
        self.assertGreater(mx.abs(changed[0] - original[0]).max().item(), 1e-6)
        self.assertTrue((changed[0][1, 4:] == -1e9).all().item())
        self.assertFalse(self.echo.training)
        for before, after in zip(original, self.echo(*self.batch), strict=True):
            np.testing.assert_array_equal(before, after)
        self.net.passes = self.echo.passes = 1
        np.testing.assert_array_equal(self.net.features(*self.batch[:2]),
                                      self.echo.features(*self.batch[:2]))
        self.net.passes = self.echo.passes = 2
        clone = PassEcho()
        clone.load_weights(tree_flatten(self.net.parameters()), strict=True)
        for model in (self.net, clone):
            np.testing.assert_array_equal(model(*self.batch)[0], changed[0])
        self.net.blocks[0].qkv.weight[0, 0] = 7.
        self.assertNotEqual(self.echo.blocks[0].qkv.weight[0, 0].item(), 7.)

    def test_bf16_gradients_reach_every_offset(self):
        master = self.net.parameters()
        self.net.update(compute_weights(master, "bf16"))
        self.net.train()
        labels = (mx.arange(12)[None] == mx.array([[5], [2], [1]])).astype(mx.float32)
        calculate = nn.value_and_grad(self.net, policy_loss)
        (loss, _), grads = calculate(self.net, *self.batch, labels,
                                     mx.array([.3, .6, .1]), full=False)
        self.assertTrue(mx.isfinite(loss).item())
        flat = dict(tree_flatten(grads))
        self.assertTrue(mx.stack([mx.isfinite(v).all() for v in flat.values()]).all().item())
        offsets = [k for k in flat if ".pass2_" in k]
        self.assertEqual(len(offsets), 16)
        for key in offsets:
            self.assertEqual(dict(tree_flatten(master))[key].dtype, mx.float32)
            self.assertGreater(mx.abs(flat[key]).max().item(), 0, key)


if __name__ == "__main__":
    unittest.main()
