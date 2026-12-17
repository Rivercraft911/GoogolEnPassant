import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from gep.models.echo import EchoModel
from gep.models.backbone import count_params
from gep.training.scale_core import ARCH, policy_loss


class EchoTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(41)
        self.model = EchoModel()
        self.x = mx.random.randint(0, 13, (2, 64))
        self.aux = mx.array([[7, 0], [0, 3]])
        self.moves = mx.random.randint(0, 64, (2, 80, 2))
        self.legal = mx.arange(80)[None, :] < mx.array([[80], [5]])
        self.batch = self.x, self.aux, self.moves, self.legal

    def test_budget_mask_and_candidate_independence(self):
        self.assertLessEqual(count_params(self.model), 471028)
        logits, value, reply = self.model(*self.batch)
        self.assertEqual(logits.shape, (2, 80))
        self.assertEqual(value.shape, (2,))
        self.assertEqual(reply.shape, (2, 80, 2, 64))
        self.assertTrue(mx.all(logits[1, 5:] == -1e9).item())
        for width in (1, 7, 31):
            order = mx.arange(width - 1, -1, -1)
            valid = self.legal[:, order]
            moves = mx.where(valid[:, :, None], self.moves[:, order], -1)
            p, v, r = self.model(self.x, self.aux, moves, valid)
            np.testing.assert_allclose(p, logits[:, order], atol=1e-6)
            np.testing.assert_allclose(r, reply[:, order], atol=1e-6)
            np.testing.assert_array_equal(v, value)

    def test_controls(self):
        p, v, r = self.model(*self.batch)
        direct, v0, r0 = self.model(*self.batch, refine=False)
        np.testing.assert_array_equal(v, v0)
        np.testing.assert_array_equal(r, r0)
        self.assertGreater(mx.abs(p - direct).max().item(), 1e-6)
        self.model.use_slots = False
        exchanged = self.model(*self.batch)[0]
        self.assertGreater(mx.abs(p - exchanged).max().item(), 1e-6)
        self.model.rounds = 1
        single = self.model(*self.batch)[0]
        self.assertGreater(mx.abs(single - exchanged).max().item(), 1e-6)
        np.testing.assert_array_equal(direct, self.model(*self.batch, refine=False)[0])

    def test_single_is_a_matched_trainable_control(self):
        mx.random.seed(41)
        single = ARCH["echo-single"]()
        self.assertEqual(count_params(single), 467862)
        self.assertEqual(single.passes, 2)
        self.assertEqual(single.rounds, 1)
        self.model.rounds = 1
        for a, b in zip(single(*self.batch), self.model(*self.batch), strict=True):
            np.testing.assert_array_equal(a, b)
        target = self.legal.astype(mx.float32) / self.legal.sum(axis=1, keepdims=True)
        (_, _), grads = nn.value_and_grad(single, policy_loss)(
            single, *self.batch, target, mx.array([.3, .7]), full=False)
        self.assertNotIn("slots", grads)
        self.assertNotIn("exchange", grads)
        for module in ("key", "query", "content", "judge", "delta"):
            grad = grads[module]["weight"]
            self.assertTrue(mx.isfinite(grad).all().item())
            self.assertGreater(mx.abs(grad).max().item(), 0)

    def test_policy_gradients(self):
        target = self.legal.astype(mx.float32) / self.legal.sum(axis=1, keepdims=True)
        calculate = nn.value_and_grad(self.model, policy_loss)
        (_, _), grads = calculate(self.model, *self.batch, target, mx.array([.3, .7]), full=False)
        for grad in (grads["slots"], grads["exchange"]["weight"]):
            self.assertTrue(mx.isfinite(grad).all().item())
            self.assertGreater(mx.abs(grad).max().item(), 0)
