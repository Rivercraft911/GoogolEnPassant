"""Exercise label returns, interruption and budget checks with tiny local files."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.data.rev2_bt4 import ENCODING, EXPORTS
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.training import rev2_labeling as cache
from tests.reporting.test_rev2_hybrid import measured


class LabelTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.gpu = "H100!"
        self.export = next(k for k, v in EXPORTS.items() if v == "f16")

    def test_no_automatic_fallback_or_changed_source(self):
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            cache.main(["--work", str(self.root), "--execute"])
        reports = {self.gpu: measured(self.gpu)}
        result = dict(stage="hybrid-pilot", source="matching", budget=30., changed_games=0,
                      reports=reports, proposal=cache.plan(reports, 30.),
                      inventory={"bt4.onnx": dict(sha256=self.export)})
        save(self.root / "result.json", result)
        save(self.root / "H100.json", reports[self.gpu])
        selected = cache.select(self.root, "matching", self.export)
        self.assertEqual(selected["gpu"], self.gpu)
        self.assertLess(selected["planned_usd"], 2.)
        with self.assertRaisesRegex(ValueError, "matching"):
            cache.select(self.root, "changed", self.export)
        (self.root / "H100.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "timing"):
            cache.select(self.root, "matching", self.export)

    def test_missing_return_and_immutable_verified_directory(self):
        path = self.root / "source.npz"
        np.savez(path, count=np.array([2, 3], dtype=np.uint8))
        source = digest(path)
        job = dict(index=0, gpu=self.gpu, export=self.export)
        entry = dict(file=path.name, sha256=source, rows=2)
        args = self.root, path, entry, job
        raw = self.root / "response.npz"
        np.savez(raw, source=source, export=self.export, encoding=ENCODING, rows=2,
                 probabilities=np.array([.4, .6, .25, .25, .5], np.float32))
        meta = dict(file="bt4-00.npz", sha256=digest(raw), rows=2, source_sha256=source,
                    export=self.export, seconds=8.)
        result = dict(job=job, device=self.gpu, meta=meta, blob=raw.read_bytes(), elapsed_s=10.)
        self.assertIsNone(cache.accept(*args))
        with self.assertRaisesRegex(ValueError, "Changed teacher"):
            cache.accept(*args, dict(result, blob=b"truncated"))
        self.assertIsNone(cache.accept(*args))
        with self.assertRaisesRegex(ValueError, "Wrong teacher"):
            cache.accept(*args, dict(result, job=dict(job, index=1)))
        self.assertEqual(cache.accept(*args, result), meta)
        (self.root / "bt4-00.npz").unlink()
        self.assertEqual(cache.accept(*args), meta)
        self.assertEqual(digest(self.root / "bt4-00.npz"), digest(raw))
        (self.root / "bt4-00.npz").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Changed teacher"):
            cache.accept(*args)

    def test_paid_time_survives_failure_and_lost_process(self):
        with patch.object(cache.time, "monotonic", side_effect=[10., 14.]):
            with self.assertRaises(InterruptedError), cache.reservation(self.root, 30):
                raise InterruptedError
        self.assertEqual(read(self.root / "attempt-0000.done")["elapsed"], 4)
        with cache.reservation(self.root, 30):
            pass
        self.assertEqual(read(self.root / "attempt-0001.json")["limit"], 26.)
        (self.root / "attempt-0001.done").unlink()
        with self.assertRaises(TimeoutError), cache.reservation(self.root, 30):
            self.fail("Lost reservation should have exhausted this run")
