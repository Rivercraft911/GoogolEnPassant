import os
from pathlib import Path
from unittest import TestCase, skipUnless

import mlx.core as mx

from benchmarks.reporting import v64_merge as report, v64_variants as variants


class MergeReportTest(TestCase):
    def setUp(self):
        self.gains = {name: dict(ci95=[0., .002]) for name in ("puzzles", "draws", "wins", "kl")}
        self.rivals = {k: dict(paired_bootstrap_95pct=[-.05, .04]) for k in ("l1", "pawn")}
        self.fits = dict(control=dict(kl=.1), raw=dict(kl=.12), merged=dict(kl=.101))
        self.direct = dict(grouped=dict(paired_bootstrap_95pct=[.45, .55]))
        self.panel = dict(fits=self.fits, comparisons=dict(merged=self.gains),
                          games=dict(direct=dict(merged=self.direct), changes=dict(merged=self.rivals)))

    def test_distinct_decisions(self):
        result = report.grade(self.panel)
        self.assertTrue(all(result[k] for k in ("policy", "direct", "transfer")))
        self.assertTrue(all(result["panels"].values()))
        self.assertAlmostEqual(result["gap_closed"], .95)
        self.gains["kl"]["ci95"][1] = .00201
        self.gains["puzzles"]["ci95"][0] = -.01
        self.gains["wins"]["ci95"][0] = -.0199
        self.direct["grouped"]["paired_bootstrap_95pct"][0] = .44999
        self.rivals["pawn"]["paired_bootstrap_95pct"][0] = -.05001
        failed = report.grade(self.panel)
        self.assertTrue(all(not failed[k] for k in ("policy", "direct", "transfer")))
        self.assertEqual(failed["panels"], {"puzzles": False, "wins": True, "draws": True})

    def test_no_raw_gap_or_missing_rival(self):
        self.fits["raw"]["kl"] = .1
        result = report.grade(self.panel)
        self.assertIsNone(result["gap_closed"])
        self.assertFalse(result["policy"])
        del self.rivals["l1"]
        with self.assertRaisesRegex(ValueError, "rival"):
            report.grade(self.panel)

    @skipUnless(os.getenv("V64_SERIES_WORK"), "Provide a completed reference on the SSD")
    def test_original_player_reproduces_scores_panels_and_kl(self):
        work = Path(os.environ["V64_SERIES_WORK"]).resolve()
        with mx.stream(mx.cpu):
            ref = report.dev.finished(work, work/"v64/scale/book-6411-10m")
            record = variants.evaluate(work, 6411, dict(control=ref), lambda: report.dev.guard(work), "test")
            self.assertEqual(record["fits"]["control"]["panels"]["puzzles"]["count"], 7297)
            self.assertEqual(record["games"]["scores"]["control"]["pawn"]["completed"], 192)
