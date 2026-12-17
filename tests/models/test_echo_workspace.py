import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from gep.models.echo import EchoModel
from gep.models.echo_workspace import EchoWorkspace
from gep.models.backbone import count_params
from gep.training.scale_core import compute_weights, policy_loss


class EchoWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(701)
        self.player = EchoWorkspace()
        self.pieces = mx.random.randint(0, 13, (2, 64))
        self.aux = mx.array([[0, 0], [7, 3]])
        self.moves = mx.random.randint(0, 64, (2, 80, 2))
        self.legal = mx.arange(80)[None] < mx.array([[80], [5]])
        self.batch = self.pieces, self.aux, self.moves, self.legal

    def test_budget_and_one_read_control(self):
        self.assertEqual(count_params(self.player), 470494)
        self.assertLess(count_params(self.player) * 2, 942057)
        self.assertEqual((len(self.player.blocks), self.player.passes), (4, 2))
        self.assertEqual(self.player.slots.shape, (8, 64))
        with self.assertRaises(ValueError):
            EchoWorkspace(rounds=3)
        mx.random.seed(701)
        reference = EchoModel(rounds=1)
        self.player.rounds = 0
        for actual, expected in zip(self.player(*self.batch), reference(*self.batch)):
            np.testing.assert_array_equal(actual, expected)

    def test_move_order_padding_and_batch_independence(self):
        p, v, r = self.player(*self.batch)
        self.assertEqual((p.shape, v.shape, r.shape), ((2, 80), (2,), (2, 80, 2, 64)))
        self.assertTrue(mx.all(p[1, 5:] == -1e9).item())
        for order in (mx.array([3]), mx.array([2, 7, 79, 0, 2, 4])):
            valid = self.legal[:, order]
            moves = mx.where(valid[:, :, None], self.moves[:, order], 999)
            z, y, q = self.player(self.pieces, self.aux, moves, valid)
            np.testing.assert_allclose(z, p[:, order], atol=1e-6)
            np.testing.assert_array_equal(y, v)
            np.testing.assert_allclose(q, r[:, order], atol=1e-6)
        for actual, expected in zip(self.player(*(a[1:] for a in self.batch)), (p, v, r)):
            np.testing.assert_allclose(actual, expected[1:], atol=2e-6)

    def test_additive_movewise_and_workspace_paths(self):
        full, v, r = self.player(*self.batch)
        workspace = self.player(*self.batch, move_read=False)[0]
        direct = self.player(*self.batch, refine=False)[0]
        self.player.rounds = 1
        once, v1, r1 = self.player(*self.batch)
        self.player.rounds = 0
        echo = self.player(*self.batch)[0]
        for a, b in ((full, once), (once, echo), (workspace, direct), (echo, direct)):
            self.assertGreater(mx.abs(a - b).max().item(), 1e-6)
        np.testing.assert_allclose(full - echo, workspace - direct, atol=1e-6)
        np.testing.assert_array_equal(v, v1)
        np.testing.assert_array_equal(r, r1)

    def test_bf16_policy_gradient_reaches_both_paths(self):
        self.player.update(compute_weights(self.player.parameters(), "bf16"))
        self.assertEqual(self.player.blocks[0].qkv.weight.dtype, mx.bfloat16)
        self.assertEqual(self.player.write.weight.dtype, mx.float32)
        labels = (mx.arange(80)[None] == mx.array([[5], [2]])).astype(mx.float32)
        calculate = nn.value_and_grad(self.player, policy_loss)
        (loss, _), gradients = calculate(self.player, *self.batch, labels,
                                         mx.array([.3, .6]), full=False)
        self.assertTrue(mx.isfinite(loss).item())
        flat = dict(tree_flatten(gradients))
        self.assertTrue(mx.stack([mx.isfinite(g).all() for g in flat.values()]).all().item())
        for key in ("slots", "gain", "write.weight", "exchange.weight",
                    "query.weight", "judge.weight", "content.weight", "key.weight"):
            self.assertGreater(mx.abs(flat[key]).max().item(), 0., key)
