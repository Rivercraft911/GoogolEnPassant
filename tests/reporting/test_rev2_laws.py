from copy import deepcopy
import json
import math
import unittest

from benchmarks.reporting import rev2_laws as laws


class LossCurveTest(unittest.TestCase):
    def setUp(self):
        self.early = dict(millions=1, kl=.7, l1=.15, pawn=.25)
        self.late = dict(millions=4, kl=.4, l1=.30, pawn=.5)

    def test_fit_is_exact_at_both_anchors_and_approaches_the_floor(self):
        c = laws.fit(self.early, self.late, .25)
        self.assertAlmostEqual(c.alpha, .5)
        self.assertAlmostEqual(c.floor, .1)
        self.assertAlmostEqual(c.estimate(16)["kl"], .25)
        self.assertAlmostEqual(c.estimate(1e30)["kl"], c.floor)
        for anchor in (self.early, self.late):
            for key, value in c.estimate(anchor["millions"]).items():
                self.assertAlmostEqual(value, anchor[key])

    def test_bad_inputs(self):
        for a, b, f in [(self.late, self.early, 0), (self.early, self.early, .1),
                        (self.early, self.late, 1), (self.early, dict(self.late, kl=.9), .3),
                        (self.early, dict(self.late, kl=math.nan), .3)]:
            with self.assertRaises(ValueError):
                laws.fit(a, b, f)
        c = laws.fit(self.early, self.late, .5)
        for n in (0, -1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                c.estimate(n)
        with self.assertRaises(ValueError):
            laws.logit(1)

    def test_score_trend_and_sensitivity(self):
        self.assertAlmostEqual(laws.continued_trend(self.early, self.late, 16)["pawn"], .75)
        self.assertAlmostEqual(laws.exact_floor(*(.12 + .5*n**-.4 for n in (1, 5, 10))), .12)
        self.assertIsNone(laws.exact_floor(.4, .39, .2))
        with self.assertRaises(ValueError):
            laws.exact_floor(.4, .2, .3)


class PublishedDataTest(unittest.TestCase):
    def setUp(self):
        self.loss, self.games = [json.loads((laws.RESULTS / f"v63-endpoint-{k}.json").read_text())
                                 for k in ("v59", "games")]

    def test_no_holdout_leakage(self):
        before = laws.study(self.loss, self.games)
        altered = deepcopy(self.loss)
        for row in altered["results"]["blunder"]["10"]:
            row["kl"] += .002
            row["ce"] += .002
        after = laws.study(altered, self.games)
        for a, b in zip(before["blunder_10m_backtest"], after["blunder_10m_backtest"], strict=True):
            self.assertEqual(a["estimates"], b["estimates"])
            self.assertNotEqual(a["error"]["kl"], b["error"]["kl"])
        self.assertNotEqual(before["scenarios"]["blunder"], after["scenarios"]["blunder"])

    def test_refuse_mixed_matches_or_incomplete_records(self):
        with self.assertRaises(ValueError):
            laws.observed(dict(self.loss, panel="10-11m"), self.games)
        for field, replacement in (("games", 1), ("incomplete", 1), ("observed_score_bounds", [.5, .5])):
            g = deepcopy(self.games)
            g["scores"]["book-vs-l1"]["10"][field] = replacement
            with self.assertRaises(ValueError):
                laws.observed(self.loss, g)
        self.games["scores"]["blunder-vs-l1"]["5"]["by_seed"][1]["weights"] = "other"
        with self.assertRaises(ValueError):
            laws.observed(self.loss, self.games)

    def test_checked_in_report(self):
        stored = json.loads((laws.RESULTS / "v63-laws.json").read_text())
        self.assertEqual(laws.report(laws.RESULTS), stored)
