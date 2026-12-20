import os
from pathlib import Path
from unittest import TestCase, skipUnless

from benchmarks.reporting import v64_openings as study


class OpeningCheck(TestCase):
    def test_coverage_and_replayed_rivals(self):
        for label, groups in study.FAMILIES.items():
            row = dict(starts=128, families=groups, group_plies=4, completed=1279, incomplete=1,
                       attempted=1280, openings=label, scores={"10": 0, "30": 1})
            study.compare(row, label, 2, None)
            prior = {"suites": {label: row}}
            later = dict(row, attempted=2048, completed=2047, scores={**row["scores"], "60": 1})
            study.compare(later, label, 3, prior)
            for k, v in (("starts", 96), ("families", groups-1), ("group_plies", 3), ("completed", 2048),
                         ("openings", "different"), ("scores", {"10": 1, "30": 1, "60": 1})):
                with self.subTest(suite=label, field=k), self.assertRaises(ValueError):
                    study.compare(dict(later, **{k: v}), label, 3, prior)

    @skipUnless(os.getenv("V64_OPEN_WORK"), "requires original V61 opening receipts")
    def test_opening_sources(self):
        work = Path(os.environ["V64_OPEN_WORK"]).resolve()
        _, _, excluded, initial = study.v64_extra.cohort(work, 30)
        groups = study.panels(work, excluded, initial)
        self.assertEqual({k: len(set(g)) for k, (_, _, g) in groups.items()}, study.FAMILIES)
        with self.assertRaises(ValueError):
            study.panels(work, {**excluded, "v61/suites/realistic.json": "changed"}, initial)

    @skipUnless(os.getenv("V64_OPEN_THROUGH"), "requires completed Book matches")
    def test_replay(self):
        work = Path(os.environ["V64_OPEN_WORK"]).resolve()
        n = int(os.environ["V64_OPEN_THROUGH"])
        recorded = study.read(work/f"v64/opening-eval/book-6411-openings-{n}m.json")
        self.assertEqual(study.run(work, n), recorded)
