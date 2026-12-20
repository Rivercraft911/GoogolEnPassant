import os
from pathlib import Path
from unittest import TestCase, skipUnless

import numpy as np

from benchmarks.reporting import v64_head_openings as study


class HeadOpeningsTest(TestCase):
    def setUp(self):
        keys = [a+"-"+b for a, b in study.NEW]+["six-l1", "six-pawn"]
        self.families = [i % 63 for i in range(128)]
        self.values = {k: np.full((1, 128, 2), .5) for k in keys}
        self.rows = {k: dict(attempted=256, completed=256, incomplete=0,
                             grouped=dict(families=63), observed_score_bounds=[.5, .5]) for k in keys}

    def test_signs_and_incomplete_games(self):
        self.values["six-pawn"][:] = [.25, .5]
        self.rows["six-pawn"].update(completed=192, incomplete=64, observed_score_bounds=[.25, .5])
        self.values["twelve-l1"][:] = [.75, .75]
        self.rows["twelve-l1"].update(observed_score_bounds=[.75, .75])
        report = study.summarize("realistic", self.families, self.rows, self.values)
        self.assertEqual((report["attempted"], report["incomplete"]), (2304, 64))
        self.assertEqual(report["changes"]["twelve-six"]["pawn"]["bounds"], [0, .25])
        self.assertEqual(report["changes"]["twelve-fresh"]["l1"]["bounds"], [.25, .25])
        self.assertEqual(report["changes"]["fresh-six"]["l1"]["bounds"], [0, 0])

    def test_wrong_book_missing_pairs_and_changed_results(self):
        for label, arrays in (("balanced", self.values), ("realistic", {})):
            with self.assertRaises(ValueError):
                study.summarize(label, self.families, self.rows, arrays)
        for bad in ([np.nan, .5], [.75, .25], [0, 0]):
            self.values["twelve-six"][0, 0] = bad
            with self.assertRaises(ValueError):
                study.summarize("realistic", self.families, self.rows, self.values)

    @skipUnless(os.getenv("V64_HEAD_OPENINGS_WORK"), "Needs the 12M and 10M opening results")
    def test_replay_all_games(self):
        work = Path(os.environ["V64_HEAD_OPENINGS_WORK"]).resolve()
        actual = study.run(work)
        self.assertEqual(actual, study.read(work/"v64/budget/6411/openings.json"))
        self.assertEqual(set(actual["suites"]), {"realistic", "balanced", "chaotic"})
        self.assertEqual(sum(s["attempted"] for s in actual["suites"].values()), 6912)
