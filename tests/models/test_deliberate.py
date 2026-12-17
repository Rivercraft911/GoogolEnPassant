import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from gep.models.deliberate import DeliberateModel
from gep.models.backbone import count_params
from gep.training.core import loss_fn


class DeliberateTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(41)
        self.model = DeliberateModel()
        self.x = mx.random.randint(0, 13, (2, 64))
        self.aux = mx.array([[7, 0], [0, 3]])
        self.moves = mx.random.randint(0, 64, (2, 80, 2))
        self.legal = mx.arange(80)[None, :] < mx.array([[80], [5]])

    def test_same_weights_and_zero_round_reference(self):
        model = self.model
        size = count_params(model)
        self.assertLess(size, 1_000_000)
        features = model.features(self.x, self.aux)
        rows = mx.arange(2)[:, None]
        start = model.pq(features[rows, self.moves[:, :, 0]])
        end = model.pk(features[rows, self.moves[:, :, 1]])
        direct = (start * end).sum(-1) / (32**0.5)
        value = model(self.x, self.aux, self.moves, self.legal)[1]
        previous = None
        for rounds in (0, 1, 2):
            model.rounds = rounds
            logits, v, axes = model(self.x, self.aux, self.moves, self.legal)
            self.assertEqual(count_params(model), size)
            self.assertEqual(axes.shape, (2, 80, 2, 64))
            np.testing.assert_array_equal(v, value)
            if previous is None:
                np.testing.assert_allclose(logits, mx.where(self.legal, direct, -1e9), atol=1e-6)
            else:
                self.assertGreater(mx.abs(logits - previous).max().item(), 1e-6)
            previous = logits

    def test_candidate_order_width_and_padding(self):
        logits, _, _ = self.model(self.x, self.aux, self.moves, self.legal)
        self.assertTrue(mx.all(logits[1, 5:] == -1e9).item())
        for width in (1, 5, 17):
            order = mx.arange(width - 1, -1, -1)
            valid = self.legal[:, order]
            moves = mx.where(valid[:, :, None], self.moves[:, order], -1)
            part, _, _ = self.model(self.x, self.aux, moves, valid)
            np.testing.assert_array_equal(part, logits[:, order])

    def test_existing_loss_reaches_workspace(self):
        p = self.legal.astype(mx.float32) / self.legal.sum(axis=1, keepdims=True)
        calculate = nn.value_and_grad(self.model, loss_fn)
        loss, grads = calculate(self.model, self.x, self.aux, self.moves, self.legal,
                                p, mx.array([0.3, 0.7]))
        self.assertTrue(mx.isfinite(loss).item())
        for name, grad in tree_flatten(grads["workspace"]):
            self.assertTrue(mx.all(mx.isfinite(grad)).item(), name)
            self.assertGreater(mx.abs(grad).max().item(), 0, name)
