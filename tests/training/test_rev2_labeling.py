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

    def stage(self, count=10):
        """Prepare one-row archives and a simulated teacher on the local mount."""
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
        for i in range(count):
            path = data / f"shard{i:02d}.npz"
            np.savez(path, x=x.astype(np.uint8), aux=aux.astype(np.uint8), m=moves,
                     count=np.array([2], np.uint8), marker=i)
            entries.append(dict(file=path.name, rows=1, sha256=digest(path)))
            if i < 10:
                name = path.name + ".gz"
                files[name] = pack(path, mount, entries[-1]["sha256"])
        save(files["manifest.json"], dict(shards=entries[:10]))
        teacher = MagicMock(sha=self.export)
        teacher.side_effect = lambda x, aux, m, legal: legal.astype(np.float32) / 2.
        self.enterContext(patch("benchmarks.data.rev2_bt4.Teacher", return_value=teacher))
        self.enterContext(patch.object(worker, "gpu_device", return_value="simulated"))
        self.enterContext(patch.object(worker, "MOUNT", mount))
        self.enterContext(patch.object(cache, "make_app", return_value=(MagicMock(), {self.gpu: None}, None)))
        return files, entries

    def test_interrupted_ten_shard_job_retries_only_missing_files(self):
        """Use the actual pack, worker, receipts and publish path with fake hardware."""
        files, entries = self.stage()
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

    def completed_first_pass(self):
        teacher = self.root / "v63/bt4/bt4-f16.onnx"
        teacher.parent.mkdir(parents=True)
        teacher.write_bytes(b"test weights")
        self.export = digest(teacher)
        self.enterContext(patch.dict(EXPORTS, {self.export: "f16"}))
        files, entries = self.stage(20)
        data = self.root / "v61/data"
        for i, item in enumerate(entries):
            save(data / f"audit{i:02d}.json", dict(source=item["sha256"],
                                                  protected=list(cache.PROTECTED.values()), checker=1))
        spec = data / "manifest20.json"
        save(spec, dict(shards=[dict(item, teacher=cache.L1) for item in entries]))
        self.enterContext(patch.object(cache, "MANIFEST", digest(spec)))
        self.enterContext(patch.object(cache, "BLOCK", 1))
        self.selected = dict(gpu=self.gpu, seconds=60, pilot="pilot", planned_usd=.5)
        self.request = dict(source="same", export=self.export, gate=cache.GATE, **self.selected)
        checks = inventory(files)
        with patch.object(cache, "controlled", return_value=worker.label_shard):
            cache.run(self.root, self.root, files, checks, dict(self.request, inventory=checks), MagicMock())
        self.first = self.root / "v63/labels/5m"
        self.last = self.first.parent / "10m"
        return teacher, entries

    def test_offline_extension_never_touches_primary_bundle_or_launches(self):
        self.completed_first_pass()
        argv = ["--work", str(self.root), "--extend-10m"]
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            cache.main(argv)
        with patch.object(cache, "sources", return_value="same"), patch.object(cache, "validate"), \
                patch.object(cache, "select", return_value=self.selected), patch.object(cache, "prepare") as prepare, \
                patch.object(cache, "run") as launch:
            cache.main(argv + ["--pilot", str(self.root)])
            prepare.assert_not_called()
            launch.assert_not_called()
        self.assertFalse((self.root / "v62").exists())
        self.assertFalse(self.last.exists())

    def test_extension_refuses_wrong_pilot_receipts_audit_and_raw_shard(self):
        _, entries = self.completed_first_pass()
        data = self.root / "v61/data"
        with self.assertRaisesRegex(ValueError, "different pilot"):
            cache.extension(self.root, self.root / "inputs", dict(self.request, seconds=61))
        audit = data / "audit19.json"
        saved = audit.read_bytes()
        audit.write_text("{}")
        with self.assertRaisesRegex(ValueError, "audit 19"):
            cache.extension(self.root, self.root / "inputs", self.request)
        audit.write_bytes(saved)
        receipt = self.first / "part-07/receipt.json"
        saved = receipt.read_bytes()
        receipt.unlink()
        with self.assertRaises(FileNotFoundError):
            cache.extension(self.root, self.root / "inputs", self.request)
        receipt.write_bytes(saved)
        altered = read(receipt)
        altered["meta"]["seconds"] *= .5
        receipt.unlink()
        save(receipt, altered)
        with self.assertRaisesRegex(ValueError, "receipt differs"):
            cache.extension(self.root, self.root / "inputs", self.request)
        receipt.write_bytes(saved)
        (data / entries[10]["file"]).write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            cache.extension(self.root, self.root / "inputs", self.request)
        self.assertFalse(self.last.exists())

    def test_second_pass_aliases_resume_and_publish_hardlinks(self):
        teacher, entries = self.completed_first_pass()
        original = {path: digest(path) for path in self.first.rglob("*") if path.is_file()}
        files, prefix = cache.extension(self.root, self.root / "aliases", self.request)
        files["bt4.onnx"] = teacher
        checks = inventory(files)
        self.request.update(inventory=checks)
        mount = self.root / "second-mount"
        mount.mkdir()
        for name, path in files.items():
            (mount / name).hardlink_to(path)
        self.enterContext(patch.object(worker, "MOUNT", mount))
        requested = []

        def simulate(job, checks, until):
            i = job["index"]
            requested.append(i)
            if len(requested) == 3:
                raise InterruptedError
            if len(requested) > 3:
                self.assertNotIn("shard01.npz.gz", checks)
            result = worker.label_shard(job, checks, until)
            self.assertEqual(result["meta"]["source_sha256"], entries[i+10]["sha256"])
            return result

        self.enterContext(patch.object(cache, "controlled", return_value=simulate))
        modal = MagicMock()
        args = self.root, self.root, files, checks, self.request, modal
        with self.assertRaisesRegex(ValueError, "Wrong labeling pass"):
            cache.run(*args)
        self.assertFalse(modal.mock_calls)
        with self.assertRaises(InterruptedError):
            cache.run(*args, prefix=prefix)
        self.assertFalse((self.last / "bt4.json").exists())
        cache.run(*args, prefix=prefix)
        modal.reset_mock()
        cache.run(*args, prefix=prefix)
        self.assertFalse(modal.mock_calls)
        self.assertEqual(requested, [0, 1, 2, *range(2, 10)])
        self.assertEqual(original, {path: digest(path) for path in self.first.rglob("*") if path.is_file()})
        self.assertEqual(read(self.last / "second/request.json")["seconds"], self.selected["seconds"])
        self.assertEqual(read(self.last / "second/attempt-0000.json")["limit"], self.selected["seconds"])
        _, keys = cache.labels.bind(self.last / "bt4.json", entries)
        self.assertEqual(len(keys), 20)
        for i, (path, _, source, _) in enumerate(keys):
            folder = self.first if i < 10 else self.last / "second"
            job = read(folder / f"part-{i % 10:02d}/receipt.json")
            self.assertEqual(job["job"]["index"], i % 10)
            self.assertEqual(source, entries[i]["sha256"])
            self.assertTrue(path.samefile(folder / job["meta"]["file"]))
