from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    from echo_survival import repair_target, survival_targets
finally:
    sys.path.pop(0)


class EchoSurvivalTests(unittest.TestCase):
    def setUp(self):
        self.prior = np.zeros((3, 80), np.float32)
        self.prior[:, [0, 7, 21, 79]] = [.80, .05, .05, .10]
        self.archive = np.zeros_like(self.prior)
        self.archive[:, 7] = 1
        self.slot = np.full((3, 9), -1, np.int32)
        self.slot[:, :3] = [0, 7, 21]
        self.score = np.full((3, 9), -1, np.float32)
        self.score[:, :3] = [[.1, .8, .1], [.8, .1, .1], [.4, .4, .39]]

    def test_repair_preserves_unscored_and_near_ties(self):
        p = self.prior.copy()
        y = repair_target(p, self.slot, self.score)
        np.testing.assert_array_equal(p, self.prior)
        np.testing.assert_array_equal(y[:, 79], p[:, 79])
        np.testing.assert_array_equal(y[2], p[2])
        np.testing.assert_allclose(y.sum(1), 1, atol=1e-7)
        np.testing.assert_allclose(y[0, [0, 7, 21]], [.04, .8575, .0025], atol=1e-7)
        self.assertFalse(y[p == 0].any())

    def test_replay_and_confidence_weights(self):
        y, w = survival_targets(self.prior, self.archive, self.slot, self.score)
        repaired = repair_target(self.prior, self.slot, self.score)
        replay = .75 * self.prior + .25 * self.archive
        # Both decisive leads saturate the gap factor. The first winner was unlikely.
        raw = np.array([1 + 5 * .95, 1 + 5 * .2, 1])
        np.testing.assert_allclose(w, raw / raw.mean(), atol=1e-7)
        np.testing.assert_array_equal(y[2], replay[2])
        np.testing.assert_allclose(y, (replay + (raw - 1)[:, None] * repaired) / raw[:, None],
                                   atol=1e-7)
        self.assertEqual(y.dtype, np.float32)
        self.assertEqual(w.dtype, np.float32)

    def test_runner_up_controls_weight_and_order_is_irrelevant(self):
        self.score[0, :3] = [.1, .8, .65]
        y, w = survival_targets(self.prior, self.archive, self.slot, self.score)
        self.assertAlmostEqual(float(w[0] / w[2]), 1 + 5 * .5 * .95, places=5)
        other = survival_targets(self.prior, self.archive, self.slot[:, ::-1],
                                 self.score[:, ::-1])
        np.testing.assert_array_equal(y, other[0])
        np.testing.assert_array_equal(w, other[1])

    def test_repair_never_reduces_scored_value_across_blocks(self):
        rng = np.random.default_rng(21)
        p = np.pad(rng.dirichlet(np.ones(9), 8193), ((0, 0), (0, 71)))
        j = np.tile(np.arange(9), (len(p), 1))
        s = rng.random(j.shape)
        y = repair_target(p, j, s)
        self.assertTrue((((y[:, :9] - p[:, :9]) * s).sum(1) >= -1e-7).all())
        np.testing.assert_allclose(y.sum(1), 1, atol=2e-7)

    def test_rejects_malformed_inputs(self):
        args = [self.prior, self.archive, self.slot, self.score]
        for index, column, value in [(0, 0, -.1), (1, 7, .9), (2, 0, 7), (2, 1, 80),
                                     (3, 5, .5), (3, 0, np.nan), (3, 0, 1.1)]:
            with self.subTest(index=index, column=column, value=value):
                changed = [a.copy() for a in args]
                changed[index][0, column] = value
                with self.assertRaises(ValueError):
                    survival_targets(*changed)
        with self.assertRaises(ValueError):
            survival_targets(self.prior, self.archive[:1], self.slot, self.score)
        with self.assertRaises(ValueError):
            repair_target(self.prior, self.slot.astype(float), self.score)
        self.slot[:, 1:] = -1
        self.score[:, 1:] = -1
        with self.assertRaises(ValueError):
            survival_targets(*args)


if __name__ == "__main__":
    unittest.main()
