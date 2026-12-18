import unittest

from benchmarks.data.rev2_bt4 import EXPORTS
from benchmarks.models.rev2 import SPRINT
from benchmarks.reporting.rev2_hybrid import estimate, plan
from benchmarks.reporting.rev2_sprint import GPUS, HOST, PILOT_USD, RESERVE
from benchmarks.training.rev2_hybrid import PROBES


def measured(key):
    ref = {"fp32": {}, "bf16": {}}
    half = next(k for k, v in EXPORTS.items() if v == "f16")
    metrics = dict(parity=dict(blunder=ref, book=ref), mode="ordinary",
                   variants={variant: dict(seconds_per_update=.05) for variant in SPRINT},
                   teacher=dict(teacher_export=half, rows=500_000, total_s=100.), fits={})
    for name, (size, n, _) in PROBES.items():
        metrics["fits"][name] = dict(size=size, positions=n, steps=(n+511)//512,
                                     fit_s=n / (6_000 if size == "book" else 10_000))
    return dict(job=dict(stage="hybrid-pilot", gpu=key), metrics=metrics, elapsed_s=350., setup_s=.5)


class HybridTests(unittest.TestCase):
    def test_separate_label_student_and_control_costs(self):
        key = "H100!"
        r = measured(key)
        result = estimate(key, r, 30)
        rate = (GPUS[key] + HOST) * 1.1
        self.assertAlmostEqual(result["through_first_labels"], PILOT_USD + RESERVE + 1002.5 * rate)
        seconds = 20 * 100.25 + 180 * 50.25 + 80 * (500_000 / 6_000 + .25)
        self.assertAlmostEqual(result["total"], PILOT_USD + RESERVE + seconds * rate)
        self.assertAlmostEqual(result["total"] - result["without_regret"], 40 * 50.25 * rate)
        self.assertFalse(result["full_in_budget"])
        self.assertTrue(result["first_labels_in_budget"])
        self.assertLess(result["without_regret"], 30)
        r["metrics"]["variants"]["feedback"]["seconds_per_update"] *= 2
        slow = estimate(key, r, 30)
        self.assertGreater(slow["usd"]["architectures"], result["usd"]["architectures"])
        self.assertGreater(slow["usd"]["book"], result["usd"]["book"])

    def test_only_report_completed_jobs_and_no_implicit_fallback(self):
        self.assertIsNone(plan({}, 30)["label_gpu"])
        reports = {k: measured(k) for k in GPUS}
        self.assertEqual(plan(reports, 30)["label_gpu"], "A100-40GB")
        self.assertIsNone(plan({"B200": reports["B200"]}, 8)["label_gpu"])
        reports["H100!"]["metrics"]["fits"]["book"]["steps"] -= 1
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            plan(reports, 30)
        reports["H100!"]["metrics"]["fits"].pop("book")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            plan(reports, 30)
