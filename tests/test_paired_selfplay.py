import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    import paired_selfplay as pilot
    import verify_paired_selfplay as verify
finally:
    sys.path.pop(0)


class PairedSelfplayTests(unittest.TestCase):
    def test_only_resample_after_the_forced_move(self):
        for white in (False, True):
            base = np.random.default_rng([52501, 3, int(white)]).random(pilot.SAMPLE)
            np.testing.assert_array_equal(pilot.random_stream(12501, 3, white), base)
            draws = pilot.random_stream(12501, 3, white, 12503)
            np.testing.assert_array_equal(draws, pilot.random_stream(12501, 3, white, 12503))
            first = 2 - int(white)
            np.testing.assert_array_equal(draws[:first], base[:first])
            self.assertTrue(np.all(draws[first:] != base[first:]))

    def test_two_distinct_starts_and_prior_book(self):
        seeds = (641, 642)
        groups = pilot.plan(seeds, n=2)
        boards = [board for split in groups.values() for board in split]
        self.assertEqual(len({tuple(b.move_stack[:2]) for b in boards}), 4)
        blocked = {pilot.family(b) for b in boards}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "exclude.json"
            path.write_text(json.dumps([{"uci": [m.uci() for m in b.move_stack]} for b in boards]))
            fresh = pilot.plan(seeds, [path], n=2)
        self.assertTrue(blocked.isdisjoint(pilot.family(b) for g in fresh.values() for b in g))
        with self.assertRaises(ValueError):
            pilot.plan([641, 641], n=2)

    def test_tied_logits_keep_legal_order_and_exclude_zero_padding(self):
        scores = np.array([-4., -3., -3.])
        for rank in (0, 1):
            row = pilot.record(rank, True, [16, 7, 19], scores, np.zeros((3, 32)))
            np.testing.assert_array_equal(row["indices"], [1, 2])
            self.assertEqual(row["action"], 1 + rank)
            self.assertAlmostEqual(row["probabilities"].sum(), 1.)
            self.assertFalse(row["probabilities"][3:].any())

    def test_truncation_and_disagreement(self):
        def pair(a, b):
            return (a, "end", (1, 2), 3), (b, "end", (1, 2), 4)

        pairs = [pair("W", "D"), pair("D", "W"), pair("C", "L"), pair("D", "D")]
        scores = verify.outcomes(pairs)
        self.assertEqual(scores["better"], dict(first=1, second=1, capped=1, tie=1))
        self.assertEqual(scores["score_gap_pp"], 0)
        self.assertEqual(verify.overlap(pairs)["both_signs"], 1)
        self.assertIsNone(verify.outcomes([pair("C", "W")])["score_gap_pp"])
