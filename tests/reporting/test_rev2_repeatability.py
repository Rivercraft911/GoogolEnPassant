import unittest

import numpy as np

from benchmarks.reporting import rev2_repeatability as study


class Repeatability(unittest.TestCase):
    def test_align_proposals_and_rivals(self):
        data = np.zeros((2, 4, 2, 2))
        data[:, :, 0, 0] = .5
        data[:, :, 1, 1] = 1.
        slots = np.array([1, 0], dtype=np.uint8)
        expected = np.array([[.25]*4, [-.25]*4])
        np.testing.assert_array_equal(study.margins(data, slots), expected)
        np.testing.assert_array_equal(study.margins(data[:, :, ::-1], 1-slots), expected)
        with self.assertRaisesRegex(ValueError, "four repeats"):
            study.margins(data[:, :3], slots)
        data[0, 1, 0, 0] = .25
        with self.assertRaisesRegex(ValueError, "two proposals"):
            study.margins(data, slots)

    def test_directed_splits_and_ties(self):
        samples = np.array([[1, 1, -1, -1], [1, 1, 0, 0], [0, 0, 0, 0], [-1]*4])
        rows = study.split(samples)
        np.testing.assert_array_equal(rows[:, :3], [[0, 2, 0], [4, 0, 1], [0, 0, 0], [6, 0, 0]])
        for order in [[0, 3, 2, 1], [1, 0, 2, 3]]:
            np.testing.assert_allclose(study.split(-samples[:, order])[:, :3], rows[:, :3])
        with self.assertRaisesRegex(ValueError, "preferences"):
            study.estimates(rows[2]*5, 5)

    def test_variance_components(self):
        x = np.array([[.5]*4, [-.5]*4, [.5]*4, [-.5]*4])
        summary = study.estimates(study.split(x).sum(0), len(x))
        self.assertEqual(summary["share"], 1.)
        self.assertAlmostEqual(summary["observed_variance"], 1/3)
        x[0] = [.5, .5, -.5, -.5]
        summary = study.estimates(study.split(x).sum(0), len(x))
        self.assertAlmostEqual(summary["noise_per_repeat"], 1/12)
        self.assertAlmostEqual(summary["signal_variance"], x.mean(1).var(ddof=1)-1/48)

    def test_resample_whole_games(self):
        x = np.random.default_rng(77).integers(-4, 5, size=(128, 4)) / 4
        late = np.arange(len(x)) < 64
        report = study.describe(x, late, draws=192)
        self.assertEqual(study.describe(x, late, draws=192), report)
        a = report["all"]
        self.assertEqual(a["splits"], len(x)*6)
        self.assertAlmostEqual(sum(a["means"][k] for k in ("same", "reverse", "tied")), 1.)
        self.assertAlmostEqual(a["means"]["margin"], x.mean())
        self.assertAlmostEqual(a["means"]["selected"], sum(a["outcomes"])/a["splits"])
        with self.assertRaisesRegex(ValueError, "equal numbers"):
            study.describe(x, late & False, draws=2)
