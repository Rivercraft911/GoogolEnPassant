import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from gep.models.compact_reply import CompactReply
from gep.models.backbone import count_params
from gep.training.scale_core import compute_weights, policy_loss
from gep.models.shared_read import SharedRead


class SharedReadTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(701)
        self.player = SharedRead()
        self.pieces = mx.random.randint(0, 13, (2, 64))
        self.aux = mx.array([[0, 0], [15, 1]])
        self.moves = mx.random.randint(0, 64, (2, 80, 2))
        self.legal = mx.arange(80)[None] < mx.array([[80], [5]])
        self.batch = self.pieces, self.aux, self.moves, self.legal

    def test_budget_and_initial_logits(self):
        self.assertEqual(count_params(self.player), 463835)
        self.assertLessEqual(count_params(self.player), 942057 // 2)
        self.assertEqual(self.player.key.weight.shape, (2, 96))
        mx.random.seed(701)
        reference = CompactReply()
        for candidate, baseline in zip(self.player(*self.batch)[:2], reference(*self.batch)[:2]):
            np.testing.assert_array_equal(candidate, baseline)

    def test_shared_reads_independent_of_move_order_and_padding(self):
        # Open the correction so candidate-independence checks exercise both paths.
        self.player.delta.weight = mx.random.normal((1, 32)) * .1
        logits, value, reads = self.player(*self.batch)
        self.assertEqual(reads.shape, (2, 80, 2, 64))
        self.assertTrue(mx.all(reads == reads[:, :1]).item())
        self.assertTrue(mx.all(logits[1, 5:] == -1e9).item())
        direct = self.player(*self.batch, refine=False)[0]
        correction = logits[0] - direct[0]
        self.assertGreater((correction.max() - correction.min()).item(), 1e-6)
        for order in (mx.array([4]), mx.array([2, 79, 1, 7, 0, 2])):
            valid = self.legal[:, order]
            mixed = mx.where(valid[..., None], self.moves[:, order], 999)
            z, v, r = self.player(self.pieces, self.aux, mixed, valid)
            np.testing.assert_allclose(z, logits[:, order], atol=1e-6)
            np.testing.assert_array_equal(v, value)
            np.testing.assert_array_equal(r, reads[:, order])

    def test_read_path_learns_after_zero_initialized_output_opens(self):
        target = (mx.arange(80)[None] == mx.array([[2], [3]])).astype(mx.float32)
        loss_grad = nn.value_and_grad(self.player, policy_loss)

        def gradients():
            (_, _), grads = loss_grad(self.player, *self.batch, target, mx.array([.4, .6]), full=False)
            return grads

        first = gradients()
        self.assertEqual(mx.abs(first["key"]["weight"]).max().item(), 0.)
        self.player.delta.weight = self.player.delta.weight - .1 * first["delta"]["weight"]
        grads = gradients()
        for name in ("key", "content", "query", "judge"):
            grad = grads[name]["weight"]
            self.assertTrue(mx.isfinite(grad).all().item())
            self.assertGreater(mx.abs(grad).max().item(), 0., name)

    def test_mixed_precision_forward(self):
        self.player.update(compute_weights(self.player.parameters(), "bf16"))
        self.assertEqual(self.player.blocks[0].up.weight.dtype, mx.bfloat16)
        self.assertEqual(self.player.key.weight.dtype, mx.float32)
        for out in self.player(*self.batch):
            self.assertEqual(out.dtype, mx.float32)
            self.assertTrue(mx.isfinite(out).all().item())
