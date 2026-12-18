"""Synthetic paired rollups. No development openings, players or sealed inputs."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.evaluation import rev2_matches as matches
from benchmarks.reporting import rev2_replication as replication


class ReplicationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(matches, "DRAWS", 500))
        self.groups = ["a", "a", "b"]
        self.a = np.array([[[0., 0.], [1., 1.], [.5, .5]]] * 2)

    def test_shared_openings_are_resampled_together(self):
        a = self.a.copy()
        a[:, :2] = 0
        a[:, 2] = 1
        result = replication.joint(a, 1 - a, self.groups)
        self.assertEqual(result["grouped"]["paired_bootstrap_95pct"], [.5, .5])
        self.assertEqual(result["grouped"]["families"], 2)
        self.assertAlmostEqual(result["by_size"]["blunder"][0], 1 / 3)
        self.assertAlmostEqual(result["by_size"]["book"][0], 2 / 3)

    def test_caps_and_missing_seeds(self):
        b = self.a.copy()
        b[:, 0, 1] = 1
        result = replication.joint(self.a, b, self.groups)
        np.testing.assert_allclose(result["bounds"], [.5, 2 / 3])
        for invalid in (b[:1], b[:, :-1], b[..., ::-1], b + np.nan):
            with self.assertRaises(ValueError):
                replication.joint(self.a, invalid, self.groups)

    def test_opponent_bounds_flip_before_subtraction(self):
        def recipe(name):
            return dict(recipe=dict(size="book", positions=10_000_000, variant="echo",
                                    passes=2, blend={"pure": 1., "archive": 0., "echo": .8}[name]))

        data = dict(players={k: recipe(k) for k in ("pure", "archive", "echo")},
                    seeds=[6371, 6372], control="echo", book="final", scores={})
        arrays = {}
        for a, b in (("pure", "echo"), ("archive", "echo"), ("pure", "archive"),
                     *((a, k) for k in replication.league.RIVALS for a in ("pure", "echo"))):
            key = f"{a}-vs-{b}"
            scores = np.broadcast_to([.25, .5] if a == "pure" else [0., .25], (2, 3, 2))
            arrays[key] = scores
            ci = matches.grouped_interval(scores.mean(0), self.groups)
            data["scores"][key] = dict(receipt="ok", bounds=scores.mean((0, 1)).tolist(),
                                       by_seed=scores.mean(1).tolist(), interval=ci["paired_bootstrap_95pct"])

        def compare():
            return replication.compare("book", data, Path("synthetic"), "pure", self.groups)

        with (patch.object(replication, "read", lambda p: p.parent.parent.name),
              patch.object(replication, "digest", return_value="ok"),
              patch.object(replication, "opening_scores", lambda _, k: arrays[k])):
            _, scores = compare()
            self.assertEqual(scores["echo_vs_archive"][0, 0].tolist(), [.75, 1.])
            self.assertEqual(scores["change_vs_archive"][0, 0].tolist(), [-.75, -.25])
            self.assertEqual(scores["change_vs_l1"][0, 0].tolist(), [0., .5])
            data["scores"]["pure-vs-echo"]["receipt"] = "different"
            with self.assertRaisesRegex(ValueError, "receipt"):
                compare()
            data["seeds"] = [6351, 6352]
            with self.assertRaisesRegex(ValueError, "roster"):
                compare()
