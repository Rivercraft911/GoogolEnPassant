from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    from selfplay_preference import Trial, evaluate
finally:
    sys.path.pop(0)


def fake(seed=456):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(12, 5, 32))
    logits = np.tile([.3, .2, .1, -.1, -np.inf], (12, 1))
    outcomes = np.array([[1, 0], [.5, 1], [.5, .5], [1, None], [None, 0], [0, 1]] * 2, float)
    return Trial(dict.fromkeys(range(6)), [], None, np.repeat(np.arange(6), 2),
                 np.tile([0, 1], (12, 1)), logits, x, outcomes, {})


class SelfplayPreferenceTests(unittest.TestCase):
    def test_ties_caps_and_bounds(self):
        t = fake()
        self.assertEqual(t.use.sum(), 6)
        self.assertEqual(t.ok.sum(), 8)
        np.testing.assert_array_equal(t.weight[:6], [1, -.5, 0, 0, 0, -1])
        d = t.update()
        self.assertLessEqual(t.kl(d), .0005)
        self.assertLessEqual(np.linalg.norm(d), .045000001)
        t.X[~t.use] *= 30
        np.testing.assert_array_equal(t.grad(), fake().grad())

    def test_sign_flip(self):
        t = fake()
        np.testing.assert_allclose(t.grad(-np.ones(6)), -t.grad())
        self.assertLess(t.loss(t.update(), True), np.log(2))
        self.assertEqual(t.measure(np.zeros(32))["pair_flips"], 0)
        t.weight *= -1
        np.testing.assert_allclose(t.grad(), -fake().grad())

    def test_derivative(self):
        t = fake()
        eps = 1e-6
        numeric = np.array([(t.loss(-d, True) - t.loss(d, True)) / (2*eps)
                            for d in eps * np.eye(32)])
        np.testing.assert_allclose(numeric, t.grad(), atol=1e-8)
        np.testing.assert_allclose(t.kl(np.zeros(32)), 0., atol=1e-9)

    def test_controls_and_no_evidence(self):
        train, test = fake(), fake(987)
        controls = evaluate(train, test, train.update())["opening_sign_controls"]
        self.assertEqual(controls["count"], 64)
        self.assertGreaterEqual(controls["at_least_observed"], 1)
        train.outcomes[:] = .5
        train.__post_init__()
        with self.assertRaises(ValueError):
            train.update()


if __name__ == "__main__":
    unittest.main()
