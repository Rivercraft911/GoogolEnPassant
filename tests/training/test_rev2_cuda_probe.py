"""Offline kernel selection and replay guard checks."""

import unittest
from pathlib import Path
import tempfile

import mlx.core as mx
import numpy as np

from benchmarks.training import rev2_cuda_probe as probe
from benchmarks.training.rev2_cuda_relative import relative_cpu
from benchmarks.training.rev2_cuda_benchmark import qualify
from benchmarks.training.rev2_modal import ROOT, sources


class ComparisonTests(unittest.TestCase):
    def test_shortlist_requires_repeated_speedup(self):
        timings = {"baseline": [1.] * 5, "one_lucky": [.2, .8, .9, 1.1, 1.2],
                   "noise": [.98] * 5, "better": [.8, .82, .84, 1.1, .79]}
        self.assertEqual(probe.shortlist(probe.ratios(timings)), "better")
        timings.pop("better")
        self.assertIsNone(probe.shortlist(probe.ratios(timings)))
        for values in ([1.], [1., 1., 1., 1., np.nan], [0.] * 5):
            with self.assertRaises(ValueError):
                probe.ratios(dict(baseline=values))

    def test_full_fit_gate(self):
        base = dict(init="abc", params=469142, update_s=10., fit_s=12., positions=500_000,
                    size="blunder", steps=977, dev=dict(hits=3600, ce=1.93))
        fast = dict(base, update_s=8., fit_s=10.)
        report = dict(screen=dict(winner="muon", resume_max_error=0.),
                      fits=dict(blunder=dict(baseline=base, muon=fast)))
        self.assertTrue(qualify(report)["blunder"]["repeat"])
        fast["dev"] = dict(hits=3601, ce=1.96)
        self.assertFalse(qualify(report)["blunder"]["repeat"])
        fast["steps"] = 976
        with self.assertRaises(ValueError):
            qualify(report)
        del report["fits"]["blunder"]["muon"]
        self.assertEqual(qualify(report), {})

    def test_adjoint_oracle(self):
        with mx.stream(mx.cpu):
            probe.check_relative(relative_cpu)
            with self.assertRaises(AssertionError):
                probe.check_relative(lambda x: 2 * relative_cpu(x))

    def test_builds_are_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            normal, trial = Path(tmp, "plain"), Path(tmp, "trial")
            self.assertNotEqual(sources(ROOT, normal), sources(ROOT, trial, cuda_probe=True))
            for name in ("cuda_probe", "cuda_ops", "cuda_relative", "batched_muon"):
                relative = f"benchmarks/training/rev2_{name}.py"
                self.assertFalse((normal / relative).exists())
                self.assertTrue((trial / relative).is_file())
            self.assertFalse((trial / "benchmarks/training/rev2_modal.py").exists())
