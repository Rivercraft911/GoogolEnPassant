from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    from compare_continuations import compare_pairs
finally:
    sys.path.pop(0)


def pair(a, b, prefix=(1, 2)):
    return (a, "end", prefix, 3), (b, "end", prefix, 4)


class ContinuationsTests(unittest.TestCase):
    def test_reversal_ties_and_censoring(self):
        rows = [
            (pair("W", "D"), pair("D", "W")),
            (pair("D", "W"), pair("L", "D")),
            (pair("L", "L"), pair("W", "W")),
            (pair("W", "W"), pair("D", "W")),
            (pair("C", "W"), pair("D", "L")),
        ]
        report = compare_pairs(rows)
        self.assertEqual(report["complete_both"], 4)
        self.assertEqual(report["both_informative"], 2)
        self.assertEqual(report["reversed"], 1)
        self.assertEqual(report["same_winner"], 1)
        self.assertEqual(report["tie_both"], 1)
        self.assertEqual(report["tie_one"], 1)
        self.assertEqual(report["censored"], 1)
        self.assertEqual(report["transition_counts"][0][1], 1)
        self.assertEqual(report["comparable_games"], 9)
        self.assertEqual(report["changed_result"], 8)

    def test_reject_changed_root(self):
        with self.assertRaises(ValueError):
            compare_pairs([(pair("W", "D"), pair("W", "D", (1, 4)))])
