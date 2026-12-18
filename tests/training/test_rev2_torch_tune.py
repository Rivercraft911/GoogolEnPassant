from copy import deepcopy
import unittest
from unittest.mock import Mock

from benchmarks.training import rev2_modal
from benchmarks.training import rev2_torch_tune as tune


class Tests(unittest.TestCase):
    def setUp(self):
        self.methods = {tune.REFERENCE: [1.] * 5, "native+relative": [.9, .8, 1.2, .89, .87]}
        stats, candidate = tune.estimates(self.methods)
        self.stats = dict(measured=stats, winner=candidate, seconds=self.methods)
        score = dict(size="book", seed=1, params=982214, init="a", steps=977, positions=500_000, batch=512,
                     tail=288, update_s=10., elapsed_s=11., dev=dict(ce=2., hits=2900),
                     fp32=dict(changed=0, decisions=8192, mean_logit=0, max_logit=0, mean_value=0, max_value=0))
        self.group = {tune.REFERENCE: score, candidate: deepcopy(score)}
        self.group[candidate]["update_s"] = 8.

    def test_quickest_repeatable_improvement(self):
        self.assertEqual(self.stats["winner"], "native+relative")
        times = dict(self.methods, unstable=[.1, 1.2, .1, 1.2, .1])
        self.assertEqual(tune.estimates(times)[1], self.stats["winner"])
        self.assertIsNone(tune.estimates({tune.REFERENCE: [1.] * 5, "weak": [.951] * 5})[1])
        for bad in ([1.], [1., 1., 1., 1., 0], [1., 1., 1., 1., float("nan")]):
            with self.assertRaises(ValueError):
                tune.estimates({tune.REFERENCE: bad})

    def test_match_performance_portability_and_quality(self):
        self.assertTrue(tune.compare_pair(self.stats, self.group)["passed"])
        for key, value in (("update_s", 9.8), ("dev", dict(ce=2.011, hits=2900)),
                           ("dev", dict(ce=1.98, hits=2815))):
            group = deepcopy(self.group)
            group["native+relative"][key] = value
            self.assertFalse(tune.compare_pair(self.stats, group)["passed"])
        self.group[tune.REFERENCE]["fp32"]["changed"] = 9
        self.assertFalse(tune.compare_pair(self.stats, self.group)["passed"])

    def test_reject_changed_setup_or_short_runs(self):
        self.group["native+relative"]["seed"] = 2
        with self.assertRaises(ValueError):
            tune.compare_pair(self.stats, self.group)
        with self.assertRaises(ValueError):
            tune.compare_pair(dict(self.stats, measured={}), self.group)
        with self.assertRaises(ValueError):
            rev2_modal.make_app(Mock(), None, None, probe_gpu="B200", torch_tune=True)
