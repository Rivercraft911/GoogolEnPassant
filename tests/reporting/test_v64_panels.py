from unittest import TestCase
from unittest.mock import patch

from benchmarks.reporting import v64_panels as panels


class SupplementalTests(TestCase):
    def setUp(self):
        self.enterContext(patch.object(panels, "COUNTS", {"loss": 3, "wins": 3}))
        self.early = {"loss":[1., 2., 1.], "wins":[0, 1, 0]}
        self.late = {"loss":[.6, .8, .5], "wins":[1, 1, 0]}

    def test_preserve_pairing_and_name_both_endpoints(self):
        stats, diffs = panels.changes({10: self.early, 30: self.late}, 30)
        self.assertEqual(stats["10"]["wins"]["count"], 1)
        self.assertEqual(stats["30"]["wins"]["count"], 2)
        self.assertAlmostEqual(diffs["30m-10m"]["wins"]["change"], 1/3)
        self.assertLess(diffs["30m-10m"]["loss"]["change"], 0)

    def test_incomplete_or_invalid_panels(self):
        for wrong in ({}, {"wins":[0]}, {"wins":[1,2,1]}, {"loss":[1,2,float('nan')]}):
            with self.assertRaises(ValueError):
                panels.summarize({**self.early, **wrong} if wrong else {})
        with self.assertRaises(ValueError):
            panels.changes({10: self.early}, 60)
