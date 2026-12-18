import tempfile
from pathlib import Path
import unittest

from benchmarks.evaluation.rev2_matches import save
from benchmarks.training.rev2 import teacher_share
from benchmarks.training.rev2_fleet import matrix
from benchmarks.training.rev2_matrix import GROUPS, SEEDS, plan


class MatrixTests(unittest.TestCase):
    def test_matches_taper_mass_and_preserves_input_schedule(self):
        for (size, count), seeds in SEEDS.items():
            jobs = plan(GROUPS["sweep"], "bt4", size, count)
            n = count * 1_000_000
            self.assertEqual(len(jobs), 18)
            for seed in seeds:
                fade, constant = (jobs[f"{name}-{seed}"] for name in ("fade", "constant"))
                self.assertEqual(fade["method"], "fade")
                self.assertEqual(constant["method"], "raw")
                fractions = [teacher_share(.8, "fade", i, 500_000, n) for i in range(0, n, 500_000)]
                self.assertAlmostEqual(constant["blend"], sum(fractions) / len(fractions))
                self.assertEqual(fade["snapshots"], constant["snapshots"])

    def test_handoff_and_duplicate_names(self):
        jobs = plan(["archive", "echo", "feedback", "regret"], "l1", "book", 10)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "matrix.json"
            save(path, jobs)
            roster = matrix(path, "B200", "fewer_waits")
        self.assertEqual(roster["archive-6371"]["teacher"], "archive")
        self.assertEqual(roster["regret-6372"]["auxiliary"], "regret")
        self.assertEqual(roster["feedback-6371"]["variant"], "feedback")
        with self.assertRaises(ValueError):
            plan(["echo", "echo"], "l1", "blunder", 5)
