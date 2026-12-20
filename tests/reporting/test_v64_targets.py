import os
from pathlib import Path
from unittest import TestCase, skipUnless

from benchmarks.reporting import v64_targets as study


class TargetTest(TestCase):
    def sample(self):
        flags = dict(l1=[True]*30+[False]*30, pawn=[True]*45+[False]*15)
        for i, seed in enumerate(study.SEEDS):
            flags[seed, "archive"] = [True]*20+[False]*40
            flags[seed, "candidate"] = [True]*25+[False]*5+[True]*(10+i)+[False]*(20-i)
        return flags

    def test_case_not_seed_count_and_direction(self):
        rows = study.subsets(self.sample(), 60)
        misses = rows["l1_missed"]
        self.assertEqual(misses["blend"], [10, 11, 12])
        self.assertEqual(misses["blend_only"], misses["blend"])
        self.assertEqual(misses["archive_only"], [0, 0, 0])
        self.assertEqual(misses["paired"]["cases"], 30)
        self.assertEqual(misses["paired"]["by_seed"], [10/30, 11/30, 12/30])
        self.assertAlmostEqual(misses["paired"]["change"], 11/30)
        self.assertEqual(rows["both_missed"]["n"], 15)
        self.assertNotIn("paired", rows["both_missed"])
        self.assertEqual(rows["l1_solved"]["blend_only"], [5]*3)

    def test_missing_cases_cannot_be_treated_as_losses(self):
        sample = self.sample()
        sample[6222, "archive"].pop()
        with self.assertRaisesRegex(ValueError, "panel"):
            study.subsets(sample, 60)

    @skipUnless(os.getenv("V64_SERIES_WORK"), "Set V64_SERIES_WORK for exact local case replay")
    def test_same_six_historical_models_and_two_fixed_opponents(self):
        work = Path(os.environ["V64_SERIES_WORK"]).resolve()
        output = study.run(work)
        self.assertEqual(output, study.read(work/"v64/scale-eval/targets.json"))
        self.assertEqual(len(output["fits"]), 8)
        self.assertEqual(output["outcomes"]["puzzles"]["l1_missed"]["n"], 1915)
        for groups in output["outcomes"].values():
            for k in ("n", "blend", "archive", "blend_only", "archive_only"):
                a, b, c = (groups[key][k] for key in ("all", "l1_solved", "l1_missed"))
                self.assertEqual(a, b+c if k=="n" else [x+y for x,y in zip(b,c,strict=True)])
