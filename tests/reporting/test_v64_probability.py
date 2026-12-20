import os
from pathlib import Path
from unittest import TestCase, skipUnless

import numpy as np

from benchmarks.reporting import v64_probability as study


class ProbabilityTest(TestCase):
    def setUp(self):
        self.legal = np.array([[True, True, False], [True, True, True]])
        t = np.array([[.55, .45, 0], [.52, .45, .03]])
        a = np.array([[0, 1., 0], [.1, .8, .1]])
        self.targets = dict(l1=t, archive=a, blend=.8*t+.2*a)
        self.one = study.measure(np.array([[2., 0, -1e8], [1., .3, .1]]), self.targets, self.legal)
        self.two = study.measure(np.array([[1., 1, -1e8], [.1, .9, -.5]]), self.targets, self.legal)

    def test_kl_reduction_and_signed_margin(self):
        before = self.one[1]
        self.assertFalse(np.allclose(before["blend"], .8*before["l1"]+.2*before["archive"]))
        diff = study.gains(before, self.two[1])
        np.testing.assert_allclose(diff["blend"], diff["l1"]+diff["archive"], atol=1e-14)
        with self.assertRaises(ValueError):
            study.gains(dict(before, archive=before["blend"]), self.two[1])
        selected = np.array([True, True])
        out = study.group(selected, self.targets, {"a": self.one, "b": self.two},
                          [("a", "b")], distinct=True, draws=128)
        self.assertEqual(out["students"]["b"]["favorites"], dict(blend=1, l1=1))
        self.assertGreater(out["changes"]["b-a"]["change_margin"]["mean"], 0.)
        for profile in out["targets"].values():
            self.assertAlmostEqual(profile["blend"]+profile["l1"]+profile["other"], 1.)
        self.assertAlmostEqual(out["changes"]["b-a"]["blend"]["mean"], diff["blend"].mean())

    def test_illegal_or_identical_moves(self):
        with self.assertRaises(ValueError):
            study.measure(np.zeros((2, 3)), self.targets, self.legal)
        with self.assertRaises(ValueError):
            study.group(np.array([True, True]), dict(self.targets, blend=self.targets["l1"]),
                        {}, [], distinct=True)
        with self.assertRaises(ValueError):
            study.intervals({"x": np.array([np.nan])})
        delta = study.intervals({"a": np.ones(6), "b": np.zeros(6)}, draws=3)
        self.assertEqual(delta["a"]["ci95"], [1., 1.])
        self.assertEqual(delta["b"]["ci95"], [0., 0.])

    @skipUnless(os.getenv("V64_PROB_WORK"), "requires local player and offline grade receipts")
    def test_replay(self):
        work = Path(os.environ["V64_PROB_WORK"]).resolve()
        tag = os.environ["V64_PROB_TAG"]
        path = work/f"v64/scale-eval/book-{study.SEED}-probability-{tag}.json"
        self.assertEqual(study.run(work, 30 if tag == "30m" else 60, emphasis=tag == "focus"), study.read(path))
