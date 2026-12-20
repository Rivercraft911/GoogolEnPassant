import unittest

import numpy as np

from benchmarks.evaluation.v64_rl import guarded_player, opponents
from benchmarks.reporting.v64_rl import bounds, contrasts, decision, estimate, subtract
from benchmarks.reporting.v64_rl_audit import divergence, matching
from benchmarks.training.v64_rl import ARMS


class TransferTests(unittest.TestCase):
    def test_opaque_mask_keeps_leading_and_trailing_zero_bytes(self):
        hashes = [bytes([v])*31 + b"\0" for v in range(5)]
        keys = np.asarray([v.hex() for v in hashes], dtype="S64")
        mask = np.frombuffer(hashes[0]+hashes[3], dtype="V32")
        self.assertEqual(matching(mask, keys), 2)
        self.assertEqual(matching(mask, keys[[0, 0, 2, 4]]), 2)

    def test_refresh_change_is_paired_by_opponent_and_color(self):
        row = dict(opening_plies=2, opening=0, candidate_white=True, rival="book",
                   line=["e2e4", "e7e5", "g1f3"], result="*")
        other = dict(row, line=["e2e4", "e7e5", "b1c3"])
        changed = divergence([row, row], [row, other])
        self.assertEqual(changed["changed"], 1)
        self.assertEqual(changed["opponent_first"], 0)
        self.assertEqual(changed["median_plies_before_change"], 0)
        with self.assertRaisesRegex(ValueError, "Different color"):
            divergence([row], [dict(row, candidate_white=False)])

    def test_bounds_respect_seat_and_unfinished_games(self):
        games = [dict(candidate_white=i % 2 == 0, result=result)
                 for i, result in enumerate(["1-0", "1-0", "0-1", "*", "1/2-1/2", "0-1"])]
        scores = bounds(games)
        np.testing.assert_array_equal(scores, [[.5, .5], [0., .5], [.75, .75]])
        delta = subtract(scores, np.array([[.3, .4]]*3))
        np.testing.assert_allclose(delta, [[.1, .2], [-.4, .2], [.35, .45]])
        with self.assertRaisesRegex(ValueError, "paired"):
            bounds(games[:-1])

    def test_family_weighted_paired_contrasts(self):
        held = {k: np.array([[.4, .4], [.5, .5], [.3, .3]]) for k in ("parent", *ARMS)}
        held["online"] = held["online"] + .1
        held["stale"] = held["stale"] + .05
        gains = contrasts(held, ["a", "b", "b"])
        self.assertAlmostEqual(gains["online_minus_stale"]["mean"], .05)
        np.testing.assert_allclose(gains["online_minus_shuffle"]["ci95"], [.1, .1])
        np.testing.assert_allclose(gains["interaction"]["ci95"], [.05, .05])
        self.assertAlmostEqual(estimate(held["parent"], ["a", "b", "b"])["mean"], .4)
        self.assertIsNone(estimate(np.array([[0., 1.]]), ["a"])["mean"])

    def test_parent_score_cannot_replace_holdout_transfer(self):
        panel = dict(change=-.005, ci95=[-.015, .005])
        report = dict(players=dict(online=dict(
            scores=dict(parent=dict(bounds=[.55, .55], ci95=[.51, .59])),
            panels_minus_parent=dict(puzzles=panel, wins=panel, draws=panel))),
            changes=dict(online_minus_parent=dict(bounds=[.01, .01]),
                         online_minus_stale=dict(ci95=[.01, .04]),
                         online_minus_shuffle=dict(ci95=[-.01, .05])))
        gate = decision(report)
        self.assertFalse(gate["passed"])
        self.assertFalse(gate["tests"]["beats_shuffle"])
        self.assertEqual(gate["uncertain_margins"], ["puzzles"])
        report["changes"]["online_minus_shuffle"]["ci95"][0] = .001
        self.assertTrue(decision(report)["passed"])
        report["players"]["online"]["panels_minus_parent"]["wins"] = dict(change=-.03, ci95=[-.05, 0.])
        self.assertFalse(decision(report)["passed"])

    def test_holdouts_and_bounded_inference(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        self.assertEqual(opponents("parent"), ("book6222", "l1"))
        self.assertEqual(opponents("online"), ("parent", "book6222", "l1"))
        with TemporaryDirectory() as folder:
            seen = []

            def play(batch):
                seen.append(len(batch))
                return batch

            player = guarded_player(Path(folder), play)
            self.assertEqual(player(list(range(28))), list(range(28)))
            self.assertEqual(seen, [12, 12, 4])
