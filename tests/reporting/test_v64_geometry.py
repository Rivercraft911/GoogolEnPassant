import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from benchmarks.reporting import v64_geometry as study
from benchmarks.reporting import v64_heads as heads


class TestGeometry(TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(TemporaryDirectory()))
        self.chunks = [dict(seconds=5., sha256=str(i)) for i in range(4)]

    def player(self, key, seconds=10):
        row = dict(variant=key, seed=6411, weights_sha256=key, positions=2_000_000, train_s=4*seconds,
                   shards=[dict(sha256=str(i)) for i in range(4)], curve=[dict(train_s=seconds)]*4)
        return study.dev.Fit(self.temp/key, row, dict(metadata=key+"-metadata"))

    def test_time_and_teacher_cost(self):
        players = dict(reference=self.player("reference"), test=self.player("test", 5))
        price = study.price(players, self.chunks)
        self.assertEqual(price["test"]["student_speedup"], 2.)
        self.assertEqual(price["test"]["standalone_speedup"], 1.5)
        self.assertEqual(price["test"]["block_ratios"], [2.]*4)
        self.chunks[1]["sha256"] = "changed"
        with self.assertRaises(ValueError):
            study.price(players, self.chunks)
        with self.assertRaises(ValueError):
            study.players(self.temp, self.temp, ["128x4"])

    def test_full_replay_and_identical_match(self):
        lines = [s.split() for s in ("e2e4 e7e5 g1f3 b8c6", "d2d4 d7d5 c2c4 c7c6")]
        book = self.temp/"openings.json"
        study.save(book, lines)
        def pick(boards):
            return [next(iter(b.legal_moves)) for b in boards]
        def stop():
            return None
        def pair(k):
            return pick, dict(seed=6411, weights_sha256=k, metadata_sha256=k+"-metadata")
        args = (self.temp/"games", pair("alt"), pair("reference"), book, study.digest(book),
                ["a", "b"], stop, (self.player("alt"), self.player("reference")))
        result, scores = study.match(*args)
        self.assertEqual(result["completed"], 4)
        self.assertEqual(result["score"], .5)
        np.testing.assert_array_equal(scores, study.match(*args)[1])
        with self.assertRaises(ValueError):
            study.match(*args[:-1], (self.player("another"), self.player("reference")))

    def test_all_shapes_include_both_regional_matches(self):
        starts = [str(i % 50) for i in range(96)]
        self.enterContext(patch.object(study, "opening_book", return_value=(None, "", starts)))
        self.enterContext(patch.object(study, "agent", side_effect=lambda p, m, s: p.row["variant"]))
        self.enterContext(patch.object(study, "check", side_effect=lambda p, h: h))
        self.enterContext(patch.object(study.arena, "load", side_effect=lambda h: h.name if isinstance(h, Path) else h))
        self.enterContext(patch.object(study, "paired_change", return_value={}))
        def play(dest, candidate, opponent, book, sha, families, stop, expected):
            self.assertEqual(candidate, expected[0].row["variant"])
            if isinstance(expected[1], study.dev.Fit):
                self.assertEqual(opponent, expected[1].row["variant"])
            return dict(attempted=192, completed=192, incomplete=0, observed_score_bounds=[.5, .5]), None
        self.enterContext(patch.object(study, "match", side_effect=play))
        for n, games in ((2, 960), (5, 2880)):
            players = {k: self.player(k) for k in study.study.KEYS[:n]}
            report = study.games(self.temp, self.temp, players, players, lambda: None)
            self.assertEqual(report["attempted"], games)
            self.assertEqual("inner2-vs-128x4" in report["direct"], n == 5)
            self.assertEqual(set(report["direct"]), set(report["changes"]))
        prior = dict(attempted=192, completed=192, incomplete=0, observed_score_bounds=[.5, .5])
        verified = self.enterContext(patch.object(study.dev, "verify", return_value=(prior, None)))
        roster = {"ordinary": self.player("ordinary"), **players}
        with self.assertRaisesRegex(ValueError, "matched geometry"):
            study.games(self.temp, self.temp, roster, roster, lambda: None, anchor="ordinary")
        for key in players:
            for opponent in ("l1", "pawn"):
                path = self.temp/"games"/f"{key}-vs-{opponent}"
                path.mkdir(parents=True)
                (path/"summary.json").touch()
        verified.reset_mock()
        report = study.games(self.temp, self.temp, roster, roster, lambda: None, anchor="ordinary")
        self.assertEqual(verified.call_count, 2)
        self.assertEqual(report["attempted"], 3264)
        self.assertEqual(set(report["direct"]), set(players))
        self.assertEqual(set(report["changes"]), set(players))

        original = heads.prior_matches(self.temp)
        extra = {k: self.player(k) for k in heads.CONTROLS + heads.study.PRIMARY}
        with self.assertRaisesRegex(ValueError, "prior game"):
            study.games(self.temp, self.temp, extra, extra, lambda: None, prior=original, extra=heads.EXTRA)
        for path in original.values():
            path.mkdir(exist_ok=True, parents=True)
            (path/"summary.json").touch()
        verified.reset_mock()
        report = study.games(self.temp, self.temp, extra, extra, lambda: None, prior=original, extra=heads.EXTRA)
        self.assertEqual(verified.call_count, 5)
        self.assertEqual(report["attempted"]-5*192, 1344)
        self.assertEqual(set(report["direct"]), {"128x4", "128x8", "144x9", "128x8-vs-128x4"})
        self.assertEqual(set(report["direct"]), set(report["changes"]))
        with self.assertRaises(ValueError):
            list(study.contrasts(extra, "reference", [("128x8", "reference")]))
        with self.assertRaises(ValueError):
            list(study.contrasts(extra, "reference", [("144x9", "144x9")]))

    def test_cached_panel_integrity(self):
        def stub(model):
            return {}, dict(loss=[1.])
        args = (None, self.player("alt"), stub, self.temp, {"unit": True})
        cases, digest = study.cached(*args)
        self.assertEqual(cases["loss"], [1.])
        self.assertEqual(study.cached(*args)[1], digest)
        file, = self.temp.glob("*/cases.json")
        doc = study.read(file)
        doc["record"]["cases"]["loss"][0] = -2.
        file.write_text(json.dumps(doc))
        with self.assertRaises(ValueError):
            study.cached(*args)
