import unittest

from benchmarks.data.v64_repr_branches import select


class SelectionTest(unittest.TestCase):
    def test_minimum_late_value_and_early_match(self):
        first = {"a":[1950, 1000], "b":[1910, 1700], "c":[1911, 1000], "d":[1920, 1900]}
        second = {"a":[2000, 1000], "b":[1990, 1790], "c":[1992, 900], "d":[1910, 1690]}
        row = dict(suffix=["a"], checks=[first, second])
        selected = select(row)
        self.assertEqual(selected["moves"], dict(original="a", targeted="b", matched="c"))
        self.assertEqual(selected["early_gap"], 2)
        self.assertFalse(selected["matched_high"])
        first["c"][1], second["c"][1] = 1650, 1650
        self.assertEqual(selected["moves"], select(row)["moves"])
        self.assertTrue(select(row)["matched_high"])

    def test_require_three_distinct_good_moves_at_both_budgets(self):
        check = {"a":[1600, 1000], "b":[1650, 1800], "c":[1550, 900]}
        row = dict(suffix=["a"], checks=[check, check])
        self.assertIsNone(select(row))
        check["c"][0] += 1
        self.assertIsNotNone(select(row))
        check["b"][1] = 1599
        self.assertIsNone(select(row))
        self.assertIsNone(select(dict(checks=[check], suffix=["a"])))

    def test_reject_when_original_was_not_good(self):
        check = {"a":[1000, 1000], "b":[1600, 1800], "c":[1600, 1800], "d":[1600, 1800]}
        self.assertIsNone(select(dict(suffix=["a"], checks=[check, check])))
        with self.assertRaises(ValueError):
            select(dict(suffix=["a"], checks=[check, {"a":[1, 1]}]))
