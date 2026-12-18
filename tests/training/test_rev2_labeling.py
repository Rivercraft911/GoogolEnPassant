"""Exercise label returns, interruption and budget checks with tiny local files."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import chess
import numpy as np

from benchmarks.data.rev2_bt4 import ENCODING, EXPORTS
from benchmarks.data.rev2_bundle import inventory, pack
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.training import rev2_labeling as cache
from benchmarks.training import rev2_worker as worker
from gep.board import encode_boards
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

    def test_interrupted_ten_shard_job_retries_only_missing_files(self):
        """Use the actual pack, worker, receipts and publish path with fake hardware."""
        self.enterContext(redirect_stdout(StringIO()))
        data = self.root / "v61/data"
        data.mkdir(parents=True)
        mount = self.root / "mount"
        mount.mkdir()
        files = {n: mount / n for n in ("manifest.json", "bt4.onnx")}
        files["bt4.onnx"].write_bytes(b"test weights")
        x, aux, _ = encode_boards([chess.Board()])
        moves = np.zeros((1, 80, 2), dtype=np.uint8)
        moves[0, :2] = [[12, 28], [11, 27]]
        entries = []
        for i in range(10):
            path = data / f"shard{i:02d}.npz"
            np.savez(path, x=x.astype(np.uint8), aux=aux.astype(np.uint8), m=moves,
                     count=np.array([2], np.uint8), marker=i)
            entries.append(dict(file=path.name, rows=1, sha256=digest(path)))
            name = path.name + ".gz"
            files[name] = pack(path, mount, entries[-1]["sha256"])
        save(files["manifest.json"], dict(shards=entries))
        teacher = MagicMock(sha=self.export)
        teacher.side_effect = lambda x, aux, m, legal: legal.astype(np.float32) / 2.
        self.enterContext(patch("benchmarks.data.rev2_bt4.Teacher", return_value=teacher))
        self.enterContext(patch.object(worker, "gpu_device", return_value="simulated"))
        self.enterContext(patch.object(worker, "MOUNT", mount))
        self.enterContext(patch.object(cache, "make_app", return_value=(MagicMock(), {self.gpu: None}, None)))
        requested = []

        def simulate(job, checks, until):
            requested.append(job["index"])
            if len(requested) == 6:
                raise InterruptedError
            if len(requested) > 6:
                self.assertNotIn("shard00.npz.gz", checks)
            return worker.label_shard(job, checks, until)

        self.enterContext(patch.object(cache, "controlled", return_value=simulate))
        args = self.root, self.root, files, inventory(files), dict(
            gpu=self.gpu, seconds=60, export=self.export), MagicMock()
        manifest = self.root / "v63/labels/5m/bt4.json"
        with self.assertRaises(InterruptedError):
            cache.run(*args)
        self.assertFalse(manifest.exists())
        cache.run(*args)
        cache.run(*args)
        self.assertEqual(requested, [0, 1, 2, 3, 4, 5, 5, 6, 7, 8, 9])
        self.assertEqual(len(cache.labels.bind(manifest, entries)[1]), 10)
