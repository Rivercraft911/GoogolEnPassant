from unittest import TestCase

from benchmarks.reporting.v64_puzzle_match import compare


class PuzzleComparison(TestCase):
    def setUp(self):
        self.rows = [dict(Moves="a b "*n, Rating=r) for n, r in (
            (1, 1502), (1, 1540), (1, 1580), (2, 1580), (2, 1580), (2, 1580),
            (2, 1499), (4, 1580), (1, 1509), (2, 1450))]
        self.values = {
            "l1":   [1, 1, 0, 1, 0, 0, 0, 1, 1, 0],
            "pawn": [0, 0, 1, 0, 1, 1, 1, 0, 1, 0],
            2:      [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            10:     [1, 1, 1, 0, 0, 0, 0, 1, 1, 1],
        }

    def test_common_support_and_standardization(self):
        r = compare(self.rows, self.values)
        self.assertEqual(r["coverage"]["cells"], 2)
        self.assertEqual(r["coverage"]["all_cells"], 4)
        for k in ("l1", "pawn"):
            self.assertEqual(r["coverage"][k]["used"], 3)
            self.assertEqual(r["coverage"][k]["available"], 4)
            self.assertAlmostEqual(r["coverage"][k]["effective"], 8/3)
            self.assertEqual(r["comparisons"]["10m-2m"][k]["change"], .5)
        self.assertEqual(r["comparisons"]["10m-2m"]["l1_minus_pawn"]["ci95"], [0., 0.])

    def test_paired_turnover_and_replay(self):
        self.values[30] = [1, 0, 0, 1, 1, 0, 0, 1, 0, 1]
        self.values[60] = self.values[2]
        row = compare(self.rows, self.values)
        self.assertEqual(row, compare(self.rows, self.values))
        change = row["comparisons"]["30m-10m"]
        self.assertEqual(change["l1"]["change"], .25)
        self.assertEqual(change["pawn"]["change"], -.25)
        self.assertEqual(change["l1_minus_pawn"]["change"], .5)
        self.assertEqual(row["comparisons"]["60m-10m"]["l1"]["change"], -.5)

    def test_empty_or_incomplete_cells(self):
        with self.assertRaisesRegex(ValueError, "No shared"):
            compare(self.rows, {**self.values, "l1": self.values["pawn"]})
        with self.assertRaisesRegex(ValueError, "panel"):
            compare(self.rows[:-1], self.values)
        self.rows[0]["Moves"] = "a"
        with self.assertRaisesRegex(ValueError, "Invalid puzzle"):
            compare(self.rows, self.values)
