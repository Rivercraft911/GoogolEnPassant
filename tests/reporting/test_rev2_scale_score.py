import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.reporting import rev2_scale_score as score


def sample():
    families = dict(realistic=["a", "a", "b"], balanced=["c", "d"], chaotic=["e", "f"])
    rows = {k: np.full((2, len(labels), 2), .5) for k, labels in families.items()}
    return families, rows


def studies(n=2):
    return {arm: {k: dict(by_seed=[.02]*n, within_margin=True, lower_clears_margin=True)
                  for k in score.PANELS} for arm in score.ARMS}


class ScaleScoreTest(unittest.TestCase):
    def test_order_and_equal_mix(self):
        groups, a = sample()
        a["realistic"][:] = .25
        a["balanced"][:] = 1.
        a["chaotic"][:] = 0.
        first = score.summarize(a, groups, draws=19)
        self.assertEqual(first, score.summarize(dict(reversed(a.items())), groups, draws=19))
        self.assertEqual(first["families"], 6)
        self.assertEqual(first["suites"]["realistic"]["families"], 2)
        self.assertEqual(first["ci95"], [1.25/3]*2)
        self.assertEqual(first["by_seed"], [first["bounds"]]*2)

    def test_keep_seeds_and_color_bounds_together(self):
        groups, a = sample()
        a["realistic"][0] = [[0, 0], [0, 0], [1, 1]]
        a["realistic"][1] = 1 - a["realistic"][0]
        pooled = score.summarize(a, groups, draws=400)
        self.assertEqual(pooled["ci95"], [.5, .5])
        self.assertLess(pooled["by_seed"][0][0], .5)
        # Drawing two identical families or one of each gives these three possible scores.
        sims = score.draw(a["realistic"][:1], groups["realistic"], np.random.default_rng(18), 100)
        self.assertEqual(set(sims[:, 0]), {0., 1/3, 1.})

    def test_change_includes_unfinished_games(self):
        groups, a = sample()
        _, b = sample()
        a["balanced"][:] = [0, .75]
        b["balanced"][:] = [.25, 1]
        report = score.comparison(a, b, groups)
        self.assertEqual(report["suites"]["balanced"]["ci95"], [-1, .5])
        self.assertEqual(report["bounds"], [-1/3, .5/3])
        b["realistic"] = b["realistic"][:1]
        with self.assertRaises(ValueError):
            score.comparison(a, b, groups)

    def test_invalid_suite(self):
        groups, x = sample()
        for row in ([.5, 0], [np.nan, 1], [-.5, 1], [0, 2]):
            with self.assertRaises(ValueError):
                x["chaotic"][0, 0] = row
                score.summarize(x, groups, draws=2)
        groups, x = sample()
        x["balanced"] = x["balanced"][:1]
        with self.assertRaises(ValueError):
            score.summarize(x, groups, draws=2)
        groups, x = sample()
        groups["chaotic"][0] = "a"
        with self.assertRaises(ValueError):
            score.summarize(x, groups)
        del x["chaotic"]
        with self.assertRaises(ValueError):
            score.summarize(x, groups)

    @patch.object(score, "PANELS", {"wins": (2, .02)})
    def test_panel_alignment(self):
        results = dict(fresh=[{"wins": {"a": 1, "b": 0}}], replay=[{"wins": {"b": 0, "a": 1}}])
        row = score.panels(results, "fresh", "replay")["wins"]
        self.assertTrue(row["lower_clears_margin"])
        self.assertEqual(row["ci95"], [0, 0])
        results["replay"][0]["wins"] = {"b": 0, "c": 1}
        with self.assertRaises(ValueError):
            score.panels(results, "fresh", "replay")

    def test_decision_needs_replication_and_guardrails(self):
        games = dict(bounds=[.39, .42], ci95=[.34, .49], by_seed=[[.38, .41], [.40, .43]])
        checks = studies()
        result = score.evidence(games, checks)
        self.assertTrue(result["replay"]["replicated"])
        self.assertFalse(result["fresh"]["match"])
        self.assertAlmostEqual(result["replay"]["score_floor"], .58)
        self.assertAlmostEqual(result["replay"]["lower95"], .51)
        checks["replay"]["wins"]["lower_clears_margin"] = False
        self.assertFalse(score.evidence(games, checks)["replay"]["replicated"])
        games["ci95"][1] = .5
        self.assertFalse(score.evidence(games, studies())["replay"]["match"])
        games["ci95"][1] = .49
        games["by_seed"].pop()
        with self.assertRaises(ValueError):
            score.evidence(games, checks)
        self.assertFalse(score.evidence(games, studies(1))["replay"]["replicated"])

    def test_tied_second_seed(self):
        games = dict(bounds=[.58, .58], ci95=[.53, .63],
                     by_seed=[[.66, .66], [np.nextafter(.5, 1.), np.nextafter(.5, 1.)]])
        self.assertFalse(score.evidence(games, studies())["fresh"]["match"])
