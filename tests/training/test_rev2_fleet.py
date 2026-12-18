"""Synthetic fleet checks. No SDK, training, accelerator or network required."""
from contextlib import redirect_stdout
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
from threading import Barrier, Event
import time
import unittest
from unittest.mock import MagicMock, Mock, patch

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_bt4 import ENCODING
from benchmarks.data.rev2_bundle import inventory
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.models.rev2 import build
from benchmarks.training import rev2_fleet as fleet
from benchmarks.training.rev2_regret import WEIGHT
from tests.reporting.test_rev2_hybrid import measured


def sha(data):
    return hashlib.sha256(data).hexdigest()


class FleetTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.enterContext(redirect_stdout(StringIO()))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.root / "v63/fleet"
        self.out.mkdir(parents=True)
        self.path = self.root / "jobs.json"
        self.key = "H100!"
        self.recipe = dict(size="book", variant="echo", teacher="l1", seed=6351, blend=.8,
                           positions=10_000_000, snapshots=[1_000_000, 5_000_000])
        self.manifest = dict(dev="dev", shards=[dict(rows=500_000, file=f"shard{i:02d}.npz",
                                                     sha256=str(i)) for i in range(20)])
        self.report = measured(self.key)
        self.export = self.report["metrics"]["teacher"]["teacher_export"]

    def jobs(self, **rows):
        self.path.write_text(json.dumps(rows))
        return fleet.matrix(self.path, self.key, "ordinary")

    def test_matrix_and_budget_guard(self):
        for bad in (dict(seed=True), dict(teacher="other"), dict(blend=float("nan")),
                    dict(positions=1_000_000), dict(mode="override"), dict(method="random"),
                    dict(snapshots=[1200]), dict(snapshots=[1_000_000]*2),
                    dict(auxiliary="future"), dict(teacher="archive")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.jobs(player={**self.recipe, **bad})
        for rows in ({"../escape": self.recipe}, {"same": self.recipe, "Same": self.recipe}):
            with self.assertRaises(ValueError):
                self.jobs(**rows)
        self.path.write_text('{"a": {}, "a": {}}')
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            fleet.matrix(self.path, self.key, "ordinary")
        self.assertLess(fleet.limit(self.key, 2, 1200, 3.2), 3.2)
        for args in ((2, 1200, 3.), (1, 3600, 41), (1, 0, 10), (1, 10801, 40),
                     (0, 60, 40), (2, 60, float("nan"))):
            with self.assertRaises(ValueError):
                fleet.limit(self.key, *args)

    def test_offline_calibration(self):
        result = dict(stage="hybrid-pilot", source="same", changed_games=0, budget=30.,
                      reports={self.key: self.report}, inventory={"bt4.onnx": dict(sha256=self.export)},
                      proposal=dict(estimates={self.key: fleet.estimate(self.key, self.report, 30.)}))
        save(self.root / "result.json", result)
        save(self.root / "H100.json", self.report)
        self.jobs(echo=self.recipe)
        with patch.object(fleet, "sources", return_value="same"), patch.object(fleet, "run") as run, \
                patch.object(fleet, "inputs", return_value=({}, {}, {})):
            fleet.main(["--work", str(self.root), "--pilot", str(self.root), "--jobs", str(self.path),
                        "--gpu", self.key, "--workers", "2", "--seconds", "1200", "--budget", "3.2",
                        "--out", str(self.out)])
            run.assert_not_called()
        with self.assertRaisesRegex(ValueError, "pilot"):
            fleet.calibrated(self.root, "different", self.key)
        (self.root / "H100.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed"):
            fleet.calibrated(self.root, "same", self.key)

    def test_verified_prefix_with_mixed_teachers(self):
        base = self.root / "v61/data"
        base.mkdir(parents=True)
        jobs = self.jobs(book=self.recipe, bt4=dict(self.recipe, teacher="bt4", size="blunder",
                                                   positions=5_000_000, snapshots=[1_000_000]))
        doc = self.root / "bt4.json"
        shards = self.manifest["shards"]
        items = []
        for i, row in enumerate(shards[:10]):
            path = self.root / f"bt4-{i:02d}.npz"
            np.savez(base / row["file"], count=np.array([2], np.uint8))
            row.update(rows=1, sha256=sha(str(i).encode()))
            np.savez(path, source=row["sha256"], export=self.export, encoding=ENCODING, rows=1,
                     probabilities=np.array([.35, .65], dtype=np.float32))
            items.append(dict(rows=1, source_sha256=row["sha256"], export=self.export,
                              file=path.name, sha256=digest(path)))
        save(doc, dict(**fleet.labels.identity(self.export), shards=items))
        packed = self.root / "manifest.json"
        save(packed, self.manifest)
        names = ["manifest.json", "dev.npz", "reference.npz", "reference.safetensors",
                 "l1.safetensors", "screen.json", *(s["file"] + ".gz" for s in shards)]
        files = {name: packed for name in names}
        with patch.object(fleet, "prepare", return_value=(files, inventory(files))) as pack, \
                patch.object(fleet, "validate") as gate:
            with self.assertRaisesRegex(ValueError, "label-manifest"):
                fleet.inputs(self.root, jobs, None, self.export)
            send, checks, _ = fleet.inputs(self.root, jobs, doc, self.export)
            pack.assert_called_once_with(self.root, 20)
            gate.assert_called_once()
            self.assertEqual(inventory(send), checks)
            self.assertIn("bt4-09.npz", send)
            self.assertNotIn("screen.json", send)
            self.assertNotIn("l1.safetensors", send)
            self.assertNotIn("labels_sha256", jobs["book"])
            self.assertEqual(jobs["bt4"]["labels_sha256"], digest(doc))
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "teacher file"):
                fleet.inputs(self.root, jobs, doc, self.export)

    def reply(self, job, *, init="same", weights=b"model"):
        # Real metadata validation on synthetic tensors. No training or inference.
        blob = BytesIO()
        np.savez(blob, loss=np.array([1.25]), hit=np.array([True]))
        pred = blob.getvalue()
        dev = dict(hits=1, ce=1.25)
        n = job["positions"] // 500_000
        row = dict(inference="rev2", passes=2, params=982214, mlx="0.32.5", optimizer="muon",
                   batch=512, steps=977*n, warmup=256, precision="bf16", dev_sha256="dev",
                   shards=self.manifest["shards"][:n], init=init, dev=dev, weights_sha256=sha(weights))
        for key in ("seed", "variant", "size", "blend", "positions", "snapshots"):
            row[key] = job[key]
        if job["auxiliary"] != "none":
            row.update(auxiliary=job["auxiliary"], auxiliary_weight=WEIGHT, training_params=row["params"]+33)
        curve = [dict(order=str(i), positions=i*500_000, step=i*977, dev=dev) for i in range(1, n+1)]
        if job["method"] == "fade":
            row.update(teacher_adjustment="fade")
            for i, point in enumerate(curve):
                point["teacher_share"] = fleet.teacher_share(job["blend"], "fade", i*500_000,
                                                             500_000, job["positions"])
        marks = {}
        for mark in job["snapshots"]:
            count = mark // 500_000
            info = dict(row, positions=mark, steps=count*977, shards=row["shards"][:count],
                        schedule_positions=row["positions"], schedule_steps=row["steps"])
            note = json.dumps(info).encode()
            curve[count-1]["snapshot_sha256"] = sha(note)
            marks[str(mark)] = {"model.json": note, "model.safetensors": weights}
        row.update(curve=curve, predictions_sha256=sha(pred))
        files = {"model.json": json.dumps(row).encode(), "model.safetensors": weights, "predictions.npz": pred}
        metrics = {k: row[k] for k in ("size", "positions", "params", "steps", "dev")}
        return dict(job=job, device="NVIDIA H100", elapsed_s=25., mlx=row["mlx"], files=files,
                    snapshots=marks, metrics=dict(weights=row["weights_sha256"], **metrics))

    def test_cpu_round_trip_of_untrained_book_and_snapshot(self):
        job = self.jobs(book=dict(self.recipe, snapshots=[1_000_000]))["book"]
        path = self.root / "example.safetensors"
        build("book", "echo").save_weights(str(path))
        args = self.out / "book", job, self.manifest, {}
        stamp = fleet.accept(*args, self.reply(job, weights=path.read_bytes()))
        self.assertEqual(fleet.accept(*args), stamp)
        returned = self.reply(job, weights=path.read_bytes())
        returned["device"] = "NVIDIA A100"
        with self.assertRaisesRegex(ValueError, "measurements"):
            fleet.accept(self.out / "other", job, self.manifest, {}, returned)

    @patch.object(fleet, "load_model")
    def test_interruption_resume_and_no_games(self, load_model):
        jobs = self.jobs(control=self.recipe, changed=dict(self.recipe, method="fade", auxiliary="regret_shuffled"))
        request = dict(seconds=60, budget=1., gpu=self.key, workers=1, jobs=jobs, inventory={})
        modal, worker, grader = MagicMock(), MagicMock(), MagicMock()
        worker.spawn.return_value.get.side_effect = [self.reply(jobs["control"]), InterruptedError(),
                                                    self.reply(jobs["changed"])]
        args = self.root, self.out, request, {}, self.manifest, self.root, modal
        with patch.object(fleet, "make_app", return_value=(MagicMock(), {self.key: worker}, grader)):
            with self.assertRaises(InterruptedError):
                fleet.run(*args)
            self.assertFalse((self.out / "result.json").exists())
            fleet.run(*args)
            self.assertEqual(set(read(self.out / "result.json")["models"]), set(jobs))
            self.assertEqual(worker.spawn.call_count, 3)
            self.assertFalse(grader.mock_calls)
            modal.reset_mock()
            fleet.run(*args)
            self.assertFalse(modal.mock_calls)
            self.assertEqual(load_model.call_count, 15)
            (self.out / "models/control/at-1000000/model.safetensors").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "snapshot"):
                fleet.run(*args)
            self.assertFalse(modal.mock_calls)

    @patch.object(fleet, "load_model")
    def test_bad_matched_seed_never_published(self, _):
        job = self.jobs(test=self.recipe)["test"]
        refs = {}
        fleet.accept(self.out / "one", job, self.manifest, refs, self.reply(job))
        with self.assertRaisesRegex(ValueError, "Unmatched init"):
            fleet.accept(self.out / "two", job, self.manifest, refs, self.reply(job, init="different"))
        self.assertFalse((self.out / "two").exists())

    def test_shared_deadline_and_sibling_cancel(self):
        barrier = Barrier(2, timeout=3)
        failed, waiting, worker = Mock(), Mock(), Mock()

        def poll(timeout):
            barrier.wait()
            waiting.get.side_effect = TimeoutError
            raise TimeoutError

        waiting.get.side_effect = poll
        failed.get.side_effect = lambda timeout: barrier.wait() and None
        worker.spawn.side_effect = lambda job, *_: waiting if job == 1 else failed
        until = time.time() + 10
        with self.assertRaisesRegex(ValueError, "bad model"):
            fleet.dispatch(worker, dict(a=1, b=2, c=3), {}, 2, until, [], self.root,
                           Mock(side_effect=ValueError("bad model")))
        self.assertEqual(worker.spawn.call_count, 2)
        self.assertEqual([c.args[-1] for c in worker.spawn.call_args_list], [until, until])
        waiting.cancel.assert_called_once_with(terminate_containers=True)
        with self.assertRaises(TimeoutError):
            fleet.dispatch(worker, dict(a=1), {}, 1, time.time()-1, [], self.root, Mock())
        self.assertEqual(worker.spawn.call_count, 2)

    def test_spend_reservation_survives_lost_process(self):
        with fleet.reservation(self.out, 60):
            pass
        with fleet.reservation(self.out, 60) as until:
            self.assertLessEqual(until-time.time(), 55)
        (self.out / "attempt-0001.done").unlink()
        with self.assertRaises(TimeoutError), fleet.reservation(self.out, 60):
            self.fail("An unconfirmed reservation should block automatic retries")

    def test_worker_failure_during_publication_blocks_new_jobs(self):
        writing, cancelled = Event(), Event()
        ok, bad, worker = Mock(), Mock(), Mock()

        def fail(timeout):
            self.assertTrue(writing.wait(3))
            raise ValueError("worker failed")

        def publish(name, reply):
            writing.set()
            self.assertTrue(cancelled.wait(3))

        bad.get.side_effect = fail
        worker.spawn.side_effect = lambda job, *_: ok if job == 1 else bad
        original_touch = Path.touch

        def signal(path):
            original_touch(path)
            cancelled.set()

        with patch.object(Path, "touch", signal), self.assertRaisesRegex(ValueError, "worker failed"):
            fleet.dispatch(worker, dict(a=1, b=2, c=3), {}, 2, time.time()+10, [], self.root, publish)
        self.assertEqual(worker.spawn.call_count, 2)
        bad.cancel.assert_called_once_with(terminate_containers=True)
