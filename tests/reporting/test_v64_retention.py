"""Verify paired starts, competing controls and guardrails for the bishop test."""
import os
from pathlib import Path
from unittest import TestCase, skipUnless

from benchmarks.evaluation.rev2_matches import read
from benchmarks.reporting import v64_retention as study


class RetentionResults(TestCase):
    def test_pair_before_resampling(self):
        rows = {(s, a): [False, True] for s in (6221, 6222) for a in study.ARMS}
        rows[6221, "retainB"] = [True, True]
        rows[6222, "retainB"] = [False, False]
        change = study.grid(rows)["bishop_minus"]["finish"]
        self.assertEqual(change["change"], 0)
        self.assertEqual(change["by_parent"], [.5, -.5])
        self.assertEqual(change["gains"], 1)
        self.assertEqual(change["losses"], 1)
        self.assertEqual(change["paired_95"], [-.5, .5])
        rows[6222, "retainB"] = [True]
        with self.assertRaises(ValueError):
            study.grid(rows)

    def test_no_tradeoff_can_be_hidden_by_a_large_primary_gain(self):
        def panels():
            return {k: dict(bishop_minus={
                a: dict(change=.02, by_parent=[.01, .03], paired_95=[.005, .04])
                for a in study.ARMS[:-1]}) for k in study.COUNTS}

        self.assertTrue(study.gates(panels())["passed"])
        for check, rival, margin in [("queen", "finish", -.02), ("pawn_wins", "parent", -.02),
                                     ("bishop_draws", "parent", -.02), ("pawn_draws", "parent", -.02),
                                     ("bishop_wins", "parent", -.02), ("bishop_wins", "retainQ", 0),
                                     ("bishop_wins", "finish", 0)]:
            p = panels()
            p[check]["bishop_minus"][rival]["paired_95"][0] = margin
            self.assertFalse(study.gates(p)["passed"])
        p = panels()
        p["bishop_wins"]["bishop_minus"]["finish"]["by_parent"] = [0, .04]
        self.assertFalse(study.gates(p)["passed"])
        del p["queen"]
        with self.assertRaises(ValueError):
            study.gates(p)

    @skipUnless(os.environ.get("V64_RETENTION_WORK"), "Requires all SSD retention games")
    def test_replay(self):
        work = Path(os.environ["V64_RETENTION_WORK"]).resolve()
        expected = read(work / "v64/retention/summary.json")
        self.assertEqual(study.run(work, replay=True), expected)
