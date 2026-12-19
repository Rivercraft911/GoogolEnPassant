import json
import unittest

import numpy as np

from benchmarks.reporting import rev2_endpoint_games as games


class EndpointGamesTest(unittest.TestCase):
    def test_openings_stay_paired_across_different_numbers_of_seeds(self):
        a = np.tile(np.array([[.25, .25], [.75, .75]]), (3, 1, 1))
        b = np.tile(np.array([[.375, .375], [.875, .875]]), (5, 1, 1))
        r = games.paired_change(b, a, ["a", "b"])
        self.assertEqual(r["paired_bootstrap_95pct"], [.125, .125])
        self.assertEqual(r["bounds"], [.125, .125])
        b[:, 0, 1] = .625
        self.assertEqual(games.paired_change(b, a, ["a", "b"])["bounds"], [.125, .25])
        with self.assertRaises(ValueError):
            games.paired_change(b, a, ["a"])

    def test_development_games_match_loss_roster(self):
        result, loss = [json.loads((games.RESULTS / f"v63-endpoint-{k}.json").read_text())
                        for k in ("games", "loss")]
        old = json.loads((games.RESULTS / "v63-size-plan.json").read_text())
        self.assertEqual(result["openings"], old["openings"]["final"]["sha256"])
        self.assertEqual(result["sources"], loss["sources"])
        for name, marks in loss["results"].items():
            for rival in ("l1", "pawn"):
                scores = result["scores"][f"{name}-vs-{rival}"]
                self.assertEqual(scores.keys(), marks.keys())
                for mark, rows in scores.items():
                    self.assertEqual(rows["games"], 192 * len(marks[mark]))
                    self.assertEqual(rows["incomplete"], 0)
                    self.assertEqual(rows["grouped"]["families"], 50)
                    self.assertEqual([r["weights"] for r in rows["by_seed"]],
                                     [r["weights"] for r in marks[mark]])
                    np.testing.assert_allclose(np.mean([r["bounds"] for r in rows["by_seed"]], axis=0),
                                               rows["observed_score_bounds"])
