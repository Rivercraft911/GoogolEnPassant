import unittest

import mlx.core as mx
import numpy as np

from benchmarks.training.outcome_loss import loss, prior_probs, validate


class OutcomeLossTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.batch = dict(
            legal=np.array([[True, False, True], [True, True, False], [False, True, False]]),
            action=np.array([2, 0, 1], np.int32),
            outcome=np.array([0, 1, 2], np.int32),
            prior=np.array([[.75, 0, .25], [1, 0, 0], [0, 1, 0]], np.float32),
        )
        self.logits = mx.array([[0., 999., 0.], [0., np.log(3.), -mx.inf], [999., 0., 999.]])
        self.value = mx.array([-1., 2., 1.])
        self.wdl = mx.zeros((3, 3, 3))
        self.prior = mx.array(self.batch["prior"])

    def score(self, logits, value, wdl, prior):
        def model(x, aux, m, legal, history):
            return logits, value, wdl

        return loss(model, None, None, None, mx.array(self.batch["legal"]), None,
                    mx.array(self.batch["action"]), mx.array(self.batch["outcome"]),
                    prior, anchor=.25)

    def test_losses(self):
        wdl = self.wdl
        wdl[0, 2, 0] = np.log(2.)
        total, parts = self.score(self.logits, self.value, wdl, self.prior)
        ce = (np.log(2.) + 2 * np.log(3.)) / 3
        kl = (.75 * np.log(1.5) + .25 * np.log(.5) + np.log(4.)) / 3
        bce = (2 * np.logaddexp(0., -1.) + np.logaddexp(0., 2.) - 1.) / 3
        np.testing.assert_allclose(parts, [ce, kl, bce], rtol=1e-6)
        self.assertEqual(total.shape, ())
        self.assertAlmostEqual(total.item(), ce + .25 * kl + .5 * bce, places=6)

    def test_compiled_gradients(self):
        grad = mx.compile(mx.grad(lambda *args: self.score(*args)[0], argnums=(0, 1, 2, 3)))
        policy, value, moves, parent = grad(self.logits, self.value, self.wdl, self.prior)
        probs = np.array([[.5, 0, .5], [.25, .75, 0], [0, 1, 0]])
        np.testing.assert_allclose(policy, .25 * (probs - self.batch["prior"]) / 3, atol=1e-7)
        points = np.array([0., .5, 1.])
        expected = .5 * (1 / (1 + np.exp(-np.asarray(self.value))) - points) / 3
        np.testing.assert_allclose(value, expected, atol=1e-7)
        played = np.zeros((3, 3, 3))
        played[np.arange(3), self.batch["action"]] = (1/3 - np.eye(3)) / 3
        np.testing.assert_allclose(moves, played, atol=1e-7)
        np.testing.assert_array_equal(parent, 0.)

    def test_parent_mask_and_underflow(self):
        legal = mx.array([[True, False, True], [False, False, False]])
        logits = mx.array([[0., 999., -1000.], [0., 0., 0.]], mx.float16)
        parent = prior_probs(logits, legal)
        self.assertEqual(parent.dtype, mx.float32)
        np.testing.assert_array_equal(parent, [[1., 0., 0.], [0., 0., 0.]])
        with self.assertRaises(ValueError):
            prior_probs(logits, legal[:1])
        logits = mx.array([[-1000., 0., 0.], [0., 0., 0.], [0., 0., 0.]])
        _, parts = self.score(logits, self.value, self.wdl, self.prior)
        self.assertGreater(parts[1].item(), 249.)
        self.assertTrue(mx.isfinite(parts).all().item())

    def test_reject_broadcasting(self):
        args = [self.logits, self.value, self.wdl, self.prior]
        for i, arg in enumerate(args):
            with self.subTest(i=i), self.assertRaises(ValueError):
                self.score(*args[:i], arg[:1], *args[i+1:])

    def test_replay_validation(self):
        validate(self.batch)
        for key, index, value in [
            ("action", 0, -1), ("action", 0, 3), ("action", 0, 1), ("outcome", 1, 3),
            ("prior", 0, [.75, .25, 0]), ("prior", 0, [1.1, 0, -.1]),
            ("prior", 0, [np.nan, 0, 1]), ("prior", 0, [.5, 0, .25]), ("legal", 0, False),
        ]:
            changed = self.batch[key].copy()
            changed[index] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate({**self.batch, key: changed})
        for key, data in self.batch.items():
            for invalid in (data[:1], data.astype(np.float64), data[:0]):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    validate({**self.batch, key: invalid})
