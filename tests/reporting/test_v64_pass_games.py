import os
from pathlib import Path
from unittest import TestCase, skipUnless

import numpy as np

from benchmarks.reporting import v64_pass_games as study


class PassGamesTest(TestCase):
    def setUp(self):
        self.families = list(range(320))
        keys = {("full", "late"), ("full", "control"), ("late", "control")}
        keys.update((k, r) for k in ("control", "full", "late") for r in ("l1", "pawn"))
        self.arrays = {k: np.full((1, 320, 2), .5) for k in keys}
        self.rows = {k: dict(attempted=640, completed=640, incomplete=0,
                             observed_score_bounds=[.5, .5]) for k in keys}

    def test_directions_and_caps(self):
        self.assertEqual(study.contrasts("growth"),
                         (("matched", "control"), ("extra", "control"), ("extra", "matched")))
        self.arrays["late", "l1"][:] = [.25, .75]
        self.arrays["full", "l1"][:] = [.75, .75]
        self.rows["late", "l1"].update(completed=320, incomplete=320, observed_score_bounds=[.25, .75])
        self.rows["full", "l1"]["observed_score_bounds"] = [.75, .75]
        d = study.summarize("depth", self.rows, self.arrays, self.families)
        self.assertEqual(d["incomplete"], 320)
        self.assertEqual(d["changes"]["full-control"]["l1"]["bounds"], [.25, .25])
        self.assertEqual(d["changes"]["full-late"]["l1"]["bounds"], [0, .5])
        self.assertEqual(d["changes"]["late-control"]["l1"]["bounds"], [-.25, .25])
        self.assertEqual(d["changes"]["full-control"]["pawn"]["bounds"], [0, 0])

    def test_incomplete_or_misaligned_matchups(self):
        for families in (self.families[:-1], [0]*320):
            with self.assertRaises(ValueError):
                study.summarize("depth", self.rows, self.arrays, families)
        with self.assertRaises(ValueError):
            study.summarize("growth", self.rows, self.arrays, self.families)
        for bad in ([np.nan, .5], [.75, .25], [.75, .75]):
            self.arrays["full", "late"][0, 0] = bad
            with self.assertRaises(ValueError):
                study.summarize("depth", self.rows, self.arrays, self.families)

    @skipUnless(os.getenv("V64_PASS_WORK"), "Requires completed extended pass matches")
    def test_replay(self):
        work = Path(os.environ["V64_PASS_WORK"]).resolve()
        tag = os.environ["V64_PASS_STUDY"]
        report = study.run(work, tag)
        self.assertEqual(report, study.read(work/f"v64/pass-games/{tag}/summary.json"))
        self.assertEqual(sum(d["attempted"] for d in report["scores"].values()), 5760)
