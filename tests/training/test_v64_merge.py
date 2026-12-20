from pathlib import Path
import os
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import mlx.core as mx
import numpy as np

from benchmarks.training import v64_merge as study


class MergeTest(TestCase):
    def test_decay_coefficients_match_a_constant_gradient(self):
        with mx.stream(mx.cpu):
            for m in (10, 20, 30, 40):
                n = m*1954
                w = study.coefficients(n, 256)
                self.assertEqual(len(w), m//2+1)
                self.assertGreater(w.min(), 0.)
                self.assertAlmostEqual(w.sum(), 1.)
                # A constant unit displacement per step yields this exact decay sum.
                self.assertAlmostEqual(np.dot(w, 977*np.arange(len(w))), (n//4+1)/2, delta=.002)
            with self.assertRaisesRegex(ValueError, "full decay"):
                study.coefficients(10*1954, 256, 100)

    def test_displacements_and_convex_sum(self):
        states = [dict(a=np.array([x, 1], dtype=np.float32), b=np.asarray(x, dtype=np.float32))
                  for x in (1., -7., 5., 7.)]
        rates = [.9, .4, .25]
        weights = -np.diff([1, *rates, 0])
        merged = study.average(states, weights)
        self.assertEqual(merged["a"].dtype, np.float32)
        expected = 1 - .9*8 + .4*12 + .25*2
        self.assertAlmostEqual(merged["b"], expected)
        np.testing.assert_allclose(merged["a"], [expected, 1])
        for broken in ([], [1, 1, 0, 0], [-1, 2, 0, 0], [np.nan]*4):
            with self.assertRaises(ValueError):
                study.average(states, broken)
        states[0]["b"] = np.asarray(np.nan, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "master weights"):
            study.average(states, weights)
        del states[0]["b"]
        with self.assertRaisesRegex(ValueError, "Different states"):
            study.average(states, weights)

    @skipUnless(os.getenv("V64_SERIES_WORK"), "Provide the local series for CPU checkpoint replay")
    def test_full_optimizer_and_published_master_weights(self):
        work = Path(os.environ["V64_SERIES_WORK"]).resolve()
        with mx.stream(mx.cpu), TemporaryDirectory() as tmp:
            d = work/"v64/scale/book-6411-10m"
            progress = study.read(d/"progress.json")
            spec, history = progress["spec"], progress["curve"]
            tensors = study.restore(d/progress["state"], spec, history[-1])
            original = mx.load(str(d/"model.safetensors"))
            self.assertEqual(tensors.keys(), original.keys())
            for name, x in tensors.items():
                np.testing.assert_array_equal(x, np.asarray(original[name]))
            start = study.restore(d/"prefix.safetensors", spec, history[14])
            with self.assertRaises(ValueError):
                study.restore(d/"prefix.safetensors", spec, history[15])
            trial = study.average([start, tensors], [.25, .75])
            dest = Path(tmp)/"model"
            a = study.player(dest, trial, spec, "test", "reference")
            b = study.player(dest, trial, spec, "test", "reference")
            self.assertEqual(a.identity(), b.identity())
            with self.assertRaisesRegex(ValueError, "Different inference tensors"):
                study.player(dest, tensors, spec, "test", "reference")
