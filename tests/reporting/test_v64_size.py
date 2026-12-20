import os
from pathlib import Path
from unittest import TestCase, skipUnless

import numpy as np

from benchmarks.reporting import v64_size as study


def games(direct):
    values = {"direct": np.array([direct], dtype=float)}
    for name in study.SIZES:
        for rival in study.RIVALS_USED:
            values[name, rival] = np.full_like(values["direct"], .5)
    return values


class SizeTests(TestCase):
    def test_same_openings_cancel_in_the_change_of_lead(self):
        rows = {m: games([[.25, .25], [.75, .75]]) for m in study.MARKS}
        rows[60]["direct"] += .25
        rows[10]["book", "pawn"][:] = rows[10]["direct"]
        rows[60]["book", "pawn"][:] = rows[60]["direct"]
        rows[60]["blunder", "pawn"] += .25
        rows[60]["blunder", "l1"] += .25
        gap, change = study.paired_games(rows, ["A", "B"])
        self.assertEqual(gap["60"]["l1"]["bounds"], [-.25, -.25])
        self.assertEqual(change["60m-10m"]["pawn"]["paired_bootstrap_95pct"], [0., 0.])
        self.assertEqual(change["60m-10m"]["direct"]["paired_bootstrap_95pct"], [.25, .25])
        self.assertEqual(change["60m-10m"]["l1"]["paired_bootstrap_95pct"], [-.25, -.25])
        self.assertEqual(change["30m-10m"]["direct"]["bounds"], [0, 0])
        with self.assertRaises(ValueError):
            study.paired_games(rows, ["A"])

    def test_capped_games_bound_both_subtractions(self):
        rows = {m: games([[.25, .5]]) for m in study.MARKS}
        rows[10]["book", "l1"][:] = [.25, .5]
        rows[10]["blunder", "l1"][:] = [.25, .75]
        rows[60]["book", "l1"][:] = [.75, 1.]
        rows[60]["blunder", "l1"][:] = [.5, 1.]
        gap, change = study.paired_games(rows, ["A"])
        self.assertEqual(gap["10"]["l1"]["bounds"], [-.5, .25])
        self.assertEqual(gap["60"]["l1"]["bounds"], [-.25, .5])
        self.assertEqual(change["60m-10m"]["l1"]["bounds"], [-.5, 1.])
        self.assertEqual(change["60m-10m"]["direct"]["bounds"], [-.25, .25])
        for invalid in ([1., .5], [0., 2.], [np.nan, 1.]):
            rows[10]["direct"][:] = invalid
            with self.assertRaises(ValueError):
                study.paired_games(rows, ["A"])

    def test_pair_by_board_before_bootstrap(self):
        rows = {m: [dict(puzzles=[True, False], kl=[.125, .25]),
                    dict(puzzles=[False, True], kl=[.25, .25])] for m in study.MARKS}
        rows[60][0] = dict(puzzles=[True, True], kl=[0., .125])
        rows[60][1] = dict(puzzles=[False, False], kl=[.25, .25])
        gap, change = study.case_changes(rows)
        self.assertEqual(gap["10"]["puzzles"]["change"], 0.)
        self.assertEqual(change["60m-10m"]["puzzles"]["change"], 1.)
        self.assertEqual(change["60m-10m"]["kl"]["ci95"], [-.125, -.125])
        rows[60][0].pop("kl")
        with self.assertRaises(ValueError):
            study.case_changes(rows)

    @skipUnless(os.getenv("V64_SIZE_WORK"), "Set V64_SIZE_WORK to verify both complete development books")
    def test_published(self):
        work = Path(os.environ["V64_SIZE_WORK"]).resolve()
        saved = study.matches.read(work/"v64/scale-eval/book-6411-size.json")
        self.assertEqual(study.run(work), saved)
