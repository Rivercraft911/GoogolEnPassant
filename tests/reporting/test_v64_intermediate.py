from copy import deepcopy
import os
from pathlib import Path
from unittest import TestCase, skipUnless

from benchmarks.reporting import v64_intermediate as study


class IntermediateTests(TestCase):
    def setUp(self):
        results = study.endpoints.RESULTS
        self.first = study.read(results/"v64-early.json")
        self.refits = {m: study.read(results/f"v64-refit-{m}m.json") for m in (10, 30)}
        # Use a fixture for the final clock, independent of when the 60M report is published.
        later = self.refits[60] = deepcopy(self.refits[30])
        later["millions"] = 60
        later["observed"]["60"] = dict(weights="final")
        self.player = dict(weights="new", kl=.16, scores={"l1": [.30, .32], "pawn": [.50, .50]})

    def test_interpolation_and_unresolved_scores(self):
        r = study.compare(20, self.player, self.first, self.refits)
        self.assertEqual(r["refits"]["10"]["kind"], "extrapolation")
        self.assertEqual(r["refits"]["30"]["kind"], "interpolation")
        self.assertEqual(r["refits"]["60"]["kind"], "interpolation")
        expected = self.first["early"]["zero"]["forecast"]["20"]
        self.assertAlmostEqual(r["early"]["zero"]["errors"]["20"]["absolute"], abs(expected-.16))
        for record in r["refits"].values():
            lo, hi = record["matches"]["l1"]["flat"]["signed_pp"]
            self.assertAlmostEqual(hi-lo, 2.)
        other = study.compare(40, self.player, self.first, self.refits)
        self.assertEqual(other["refits"]["30"]["kind"], "extrapolation")

    def test_reject_mismatch_or_refitting(self):
        with self.assertRaises(ValueError):
            study.compare(30, self.player, self.first, self.refits)
        with self.assertRaises(ValueError):
            study.compare(20, dict(self.player, weights="final"), self.first, self.refits)
        with self.assertRaises(ValueError):
            study.compare(20, self.player, self.first, {10: self.refits[10]})
        self.refits[60]["observed"]["10"]["kl"] += .01
        with self.assertRaises(ValueError):
            study.compare(20, self.player, self.first, self.refits)

    @skipUnless(os.getenv("V64_MIDDLE_WORK"), "requires finished intermediate players")
    def test_replay(self):
        work = Path(os.environ["V64_MIDDLE_WORK"]).resolve()
        mark = int(os.environ["V64_MIDDLE_BUDGET"])
        path = work/f"v64/scale-eval/book-{study.SEED}-intermediate-{mark}m.json"
        self.assertEqual(study.run(work, mark), study.read(path))
