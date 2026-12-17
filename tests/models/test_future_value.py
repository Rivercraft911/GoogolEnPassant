import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from benchmarks.models.future_value import FutureValueEcho
from gep.models.backbone import count_params
from gep.models.echo import EchoModel


class FutureValueTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(4111)
        self.parent = EchoModel()
        self.parent.eval()
        self.student = FutureValueEcho(self.parent)
        valid = mx.arange(12)[None, :] < mx.array([[12], [5]])
        moves = mx.where(valid[..., None], mx.random.randint(0, 64, (2, 12, 2)), -1)
        self.batch = (mx.random.randint(0, 13, (2, 64)), mx.array([[0, 0], [3, 0]]),
                      moves, valid)

    def test_silent_start_and_trainable_subset(self):
        self.assertEqual(count_params(self.student), 470166)
        keys = dict(tree_flatten(self.student.trainable_parameters()))
        self.assertEqual(set(keys), {"projection", "judge.weight", "judge.bias"})
        observed, scalar, vector = self.student.with_predictions(*self.batch)
        for a, b in zip(self.parent(*self.batch), observed, strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(scalar, np.zeros((2, 12)))
        np.testing.assert_array_equal(vector, np.zeros((2, 12, 32)))

    def test_nonzero_projection_and_fold(self):
        self.student.projection = 0.2 * mx.random.normal((32, 32))
        base = self.parent(*self.batch)
        (logits, value, reply), scalar, orthogonal = self.student.with_predictions(*self.batch)
        self.assertGreater(mx.abs(scalar).max().item(), 1e-6)
        self.assertGreater(mx.abs(orthogonal).max().item(), 1e-6)
        self.assertTrue((scalar[1, 5:] == 0).all().item())
        self.assertTrue((orthogonal[1, 5:] == 0).all().item())
        self.assertTrue((logits[1, 5:] == -1e9).all().item())
        e = self.student.direction()
        np.testing.assert_allclose((orthogonal * e).sum(-1), 0, atol=1e-6)
        np.testing.assert_allclose(logits, base[0] + 2 * scalar, atol=1e-6)
        folded = self.student.fold()
        self.assertIs(type(folded), EchoModel)
        self.assertEqual(count_params(folded), 469142)
        actual = folded(*self.batch)
        np.testing.assert_allclose(logits, actual[0], atol=2e-6)
        np.testing.assert_array_equal(logits.argmax(-1), actual[0].argmax(-1))
        np.testing.assert_array_equal(value, actual[1])
        np.testing.assert_array_equal(reply, actual[2])
        np.testing.assert_array_equal(self.parent(*self.batch)[0], base[0])
        np.testing.assert_array_equal(self.student(*self.batch)[0], logits)
        np.testing.assert_array_equal(self.student(*self.batch, refine=False)[0],
                                      self.parent(*self.batch, refine=False)[0])

    def test_gradient_reaches_projection(self):
        def loss(model):
            (logits, _, _), _, _ = model.with_predictions(*self.batch)
            return logits[:, 0].mean()

        _, grads = nn.value_and_grad(self.student, loss)(self.student)
        self.assertGreater(mx.abs(grads["projection"]).max().item(), 0)
        self.assertGreater(mx.abs(grads["judge"]["weight"]).max().item(), 0)

    def test_direction_splits_projected_feature_change(self):
        self.parent.v3.weight = -4 * mx.eye(32)[3:4]
        student = FutureValueEcho(self.parent)
        student.projection = mx.eye(32)
        hidden = mx.arange(32, dtype=mx.float32)
        scalar, orthogonal = student.predict_change(hidden)
        self.assertEqual(scalar.item(), -3.)
        np.testing.assert_array_equal(orthogonal + scalar * student.direction(), hidden)
        self.assertEqual(orthogonal[3].item(), 0.)

    def test_reject_nonfinite_fold(self):
        self.student.projection = mx.full((32, 32), float("nan"))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.student.fold()

    def test_invalid_directions(self):
        for value in (0., float("nan"), float("inf")):
            with self.subTest(value=value):
                self.parent.v3.weight = mx.full((1, 32), value)
                with self.assertRaisesRegex(ValueError, "direction"):
                    FutureValueEcho(self.parent)
        self.student.v3.weight = mx.zeros((1, 31))
        with self.assertRaisesRegex(ValueError, "direction"):
            self.student.fold()
