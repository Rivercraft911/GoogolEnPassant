import unittest

import numpy as np

from benchmarks.reporting import rev2_difficulty as study


class DifficultyTest(unittest.TestCase):
    def test_puzzle_masks_use_solver_decisions_and_inclusive_rating_thresholds(self):
        rows = [dict(Rating=str(k), Moves="a b " * i) for i, k in enumerate((0, 1599, 1600, 2000, 2100), 1)]
        groups = study.masks(rows)
        self.assertEqual([int(group.sum()) for group in groups.values()], [5, 1, 1, 1, 2, 3, 2])
        np.testing.assert_array_equal(sum(groups[k].astype(int) for k in ("one", "two", "three", "longer")),
                                      np.ones(len(rows)))
        with self.assertRaises(ValueError):
            study.masks([dict(Rating=1500, Moves="a b c")])

    def test_gained_lost_and_unanimous_results(self):
        early = np.array([[False, True, False, True]] * 3)
        final = np.array([[True, False, True, True], [True, False, False, True], [True, False, True, False]])
        marks = {"1": early, "5": early, "10": final}
        out = study.progress(marks, np.array([True, True, True, False]), {"pawn": early[0]})
        self.assertEqual(out["gained"], [2, 1, 2])
        self.assertEqual(out["lost"], [1, 1, 1])
        self.assertEqual(out["pawn"]["student_only"], 1)
        self.assertEqual(out["pawn"]["rival_only"], 1)
        self.assertAlmostEqual(out["change"]["change"], 2/9)
