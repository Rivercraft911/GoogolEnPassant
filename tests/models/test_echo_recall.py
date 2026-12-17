from pathlib import Path
import tempfile
import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from gep.models.echo_recall import EchoRecall
from gep.models.echo_workspace import EchoWorkspace
from gep.models.backbone import count_params
from gep.training.scale_core import compute_weights, policy_loss


class EchoRecallTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(701)
        self.net = EchoRecall()
        self.pieces = mx.random.randint(0, 13, (2, 64))
        self.aux = mx.array([[0, 0], [7, 3]])
        self.moves = mx.random.randint(0, 64, (2, 12, 2))
        self.legal = mx.arange(12)[None] < mx.array([[12], [4]])
        self.batch = self.pieces, self.aux, self.moves, self.legal

    def test_budget_and_exact_closed_gates(self):
        self.assertEqual(count_params(self.net), 470558)
        self.assertLess(2 * count_params(self.net), 942057)
        self.assertEqual((len(self.net.blocks), self.net.passes), (4, 2))
        mx.random.seed(701)
        old = EchoWorkspace()
        for k in (0, 1, 2):
            old.rounds = self.net.rounds = k
            for actual, expected in zip(self.net(*self.batch), old(*self.batch), strict=True):
                np.testing.assert_array_equal(actual, expected)

    def test_strict_import_and_roundtrip(self):
        old = EchoWorkspace()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "old.safetensors"
            old.save_weights(str(path))
            new = EchoRecall.from_workspace(path)
            for actual, expected in zip(new(*self.batch), old(*self.batch), strict=True):
                np.testing.assert_array_equal(actual, expected)
            new.recall_gate = mx.full((2, 32), .4)
            dst = Path(d) / "new.safetensors"
            new.save_weights(str(dst))
            self.net.load_weights(str(dst), strict=True)
            np.testing.assert_array_equal(self.net(*self.batch)[0], new(*self.batch)[0])
            with self.assertRaises(ValueError):
                EchoRecall.from_workspace(dst)

    def test_recall_changes_candidates_not_value_or_mask(self):
        net = self.net
        net.recall_gate = mx.full((2, 32), .4)
        z, v, r = net(*self.batch)
        baseline, v0, r0 = net(*self.batch, recall=False)
        self.assertGreater(float(mx.std(z[0] - baseline[0]).item()), 1e-6)
        np.testing.assert_array_equal(v, v0)
        np.testing.assert_array_equal(r, r0)
        self.assertTrue(mx.all(z[1, 4:] == -1e9).item())
        take = mx.array([2, 6, 0, 2, 8, 1])
        mask = self.legal[:, take]
        moves = mx.where(mask[:, :, None], self.moves[:, take], 999)
        reordered = net(self.pieces, self.aux, moves, mask)[0]
        np.testing.assert_allclose(reordered, z[:, take], atol=2e-6)
        joint = mx.array([7, 1, 6, 2, 5, 4, 0, 3])
        net.gain = net.gain[joint]
        net.slots = net.slots[joint]
        np.testing.assert_allclose(net(*self.batch)[0], z, atol=2e-6)
        net.rounds = 0
        np.testing.assert_array_equal(net(*self.batch)[0], net(*self.batch, recall=False)[0])

    def test_bf16_gradient_enters_closed_gates(self):
        net = self.net
        net.update(compute_weights(net.parameters(), "bf16"))
        calculate = nn.value_and_grad(net, policy_loss)
        labels = (mx.arange(12)[None] == mx.array([[5], [2]])).astype(mx.float32)
        (loss, _), grad = calculate(net, *self.batch, labels, mx.array([.3, .6]), full=False)
        self.assertTrue(mx.isfinite(loss).item())
        flat = dict(tree_flatten(grad))
        self.assertTrue(mx.stack([mx.isfinite(x).all() for x in flat.values()]).all().item())
        self.assertTrue((mx.abs(flat["recall_gate"]).max(axis=1) > 1e-9).all().item())
        for key in ("slots", "gain", "write.weight", "exchange.weight", "judge.weight"):
            self.assertGreater(mx.abs(flat[key]).max().item(), 0., key)
