import unittest

import mlx.core as mx
import numpy as np

from benchmarks.training.v64_speed import differences, label_variants, orders, summarize
from benchmarks.models.v64_teacher import sdpa, fused


class TimingTests(unittest.TestCase):
    def test_small_batches_keep_the_original_teacher(self):
        small = label_variants(True)
        self.assertEqual(small["reference"], label_variants(False)["reference"])
        self.assertEqual(list(small.values()), [(None, n) for n in (64, 16, 24, 32, 48)])
        self.assertEqual(label_variants(False)["fused64"], (fused, 64))

    def test_measure_full_probabilities_and_flips(self):
        a = np.array([[.7, .3, 0], [.5, .5, 0]], dtype=np.float32)
        b = np.array([[.6, .4, 0], [.4, .6, 0]], dtype=np.float32)
        self.assertTrue(differences(a, a.copy())["exact"])
        result = differences(a, b)
        self.assertFalse(result["exact"])
        self.assertEqual(result["flips"], 1)
        self.assertAlmostEqual(result["mean_tv"], .1)
        with self.assertRaises(ValueError):
            differences(a, a[:-1])
        b[1, 0] = np.nan
        with self.assertRaises(ValueError):
            differences(a, b)

    def test_median_of_paired_ratios(self):
        runs = [{"reference": dict(rate=a), "test": dict(rate=b)}
                for a, b in ((100., 80.), (25., 75.), (30., 60.))]
        row = summarize(runs)["test"]
        self.assertEqual(row["paired_ratios"], [.8, 3., 2.])
        self.assertEqual(row["faster"], 2)
        self.assertEqual(row["gain"], 2.)
        with self.assertRaises(ValueError):
            summarize([*runs, {}])
        for order in orders(list(range(7)), 3):
            self.assertEqual(sorted(order), list(range(7)))

    def test_scaled_attention_with_spatial_bias(self):
        with mx.stream(mx.cpu):
            rng = np.random.default_rng(64)
            def values(*shape):
                return mx.array(rng.normal(size=shape).astype(np.float32))
            q, k, v, mix = (values(2, 8, 64, 10) for _ in range(4))
            rays = values(2, 64, 10, 64)
            offset = values(1, 8, 64, 64)
            bias = offset + (mix.swapaxes(1, 2) @ rays).swapaxes(1, 2) / 10**.5
            expected = mx.softmax(q @ k.swapaxes(-2, -1) / 10**.5 + bias, axis=-1) @ v
            actual = sdpa(q, k, v, mix, rays, offset)
            np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-5, atol=2e-6)
            with self.assertRaises(ValueError):
                fused(q, k, v, mix, rays, offset[0])
