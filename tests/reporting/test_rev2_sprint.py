import unittest

from benchmarks.models.rev2 import SPRINT
from benchmarks.reporting.rev2_sprint import GPUS, estimate, matrix, plan, rank


def measured(name, seconds):
    variants = {k: dict(seconds_per_update=.03) for k in SPRINT}
    return dict(job=dict(gpu=name), setup_s=1.,
                metrics=dict(steps=1954, variants=variants, parity=dict(fp32={}, bf16={}),
                             fit_s=seconds, mode="ordinary"))


class SprintPlanTests(unittest.TestCase):
    def test_complete_grid_and_fresh_seeds(self):
        first, games = matrix("screen")
        last, final = matrix("final", "reinject")
        self.assertEqual((len(first), len(games), len(last), len(final)), (24, 46, 8, 14))
        self.assertEqual(sum(j["positions"] for j in [*first.values(), *last.values()]), 64_000_000)
        self.assertEqual(len(set(games + final)) * 256, 15_360)
        self.assertTrue({j["seed"] for j in first.values()}.isdisjoint(j["seed"] for j in last.values()))
        for jobs, pairs in ((first, games), (last, final)):
            for a, b in pairs:
                if b != "l1":
                    self.assertEqual(jobs[a]["seed"], jobs[b]["seed"])
                    if jobs[a]["variant"] != "echo":
                        self.assertEqual(jobs[a]["blend"], jobs[b]["blend"])
        with self.assertRaises(ValueError):
            matrix("final", "echo")

    def test_transfer_and_caps_affect_selection(self):
        jobs, games = matrix("screen")
        scores = {pair: (.5, .5) for pair in games}
        self.assertIsNone(rank(jobs, games, scores)["advance"])
        for a, b in games:
            if jobs[a]["variant"] == "feedback" and b != "l1":
                scores[a, b] = (.55, .55)
        self.assertEqual(rank(jobs, games, scores)["advance"], "feedback")
        scores["echo-80-6301", "l1"] = (.5, .51)
        self.assertIsNone(rank(jobs, games, scores)["advance"])
        scores.popitem()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            rank(jobs, games, scores)

    def test_completed_work_and_budget(self):
        self.assertAlmostEqual(estimate("H100!", 4), 18.14, places=2)
        self.assertAlmostEqual(estimate("A100-40GB", 8), 19.17, places=2)
        self.assertAlmostEqual(estimate("B200", 2), 15.95, places=2)
        equal = {key: measured(key, 100.) for key in GPUS}
        result = plan(equal, 10, 30)
        self.assertTrue(result["fits_hour"])
        self.assertEqual((result["gpu"], result["workers"]), ("A100-40GB", 8))
        self.assertLessEqual(result["usd"], 26.)
        fast = {**equal, "B200": measured("B200", 15.)}
        self.assertEqual(plan(fast, 5, 30)["gpu"], "B200")
        self.assertFalse(plan(equal, 400, 30)["fits_hour"])
        self.assertIsNone(plan({}, 10, 30))
        with self.assertRaises(ValueError):
            plan(equal, 10, 33)
        equal["H100!"]["metrics"]["steps"] = 1953
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            plan(equal, 10, 30)
