import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from benchmarks.reporting import v64_geometry as study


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
