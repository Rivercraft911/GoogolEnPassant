"""Exercise the scheduling and fail-closed checks without an account or accelerator."""
from contextlib import redirect_stdout
import gzip
import hashlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from benchmarks.training import rev2_modal as runner
from benchmarks.training import rev2_tournament as arena
from benchmarks.training import rev2_worker as worker
from benchmarks.data.rev2_bt4 import EXPORTS
from benchmarks.evaluation.rev2_matches import digest, read, save
from tests.reporting.test_rev2_sprint import measured


def sha(data):
    return hashlib.sha256(data).hexdigest()


class WorkerTests(unittest.TestCase):
    def test_probe_and_fleet_use_the_pilot_cuda_runtime(self):
        packages = []
        for kwargs in (dict(hybrid=True), dict(probe_gpu="B200"),
                       dict(fleet=dict(gpu="B200", workers=2))):
            modal = Mock()
            base = modal.Image.debian_slim.return_value.apt_install.return_value
            runner.make_app(modal, self.root, Mock(), **kwargs)
            first = base.pip_install.call_args_list[0].args
            packages.append(first)
            self.assertIn("onnxruntime-gpu[cuda,cudnn]==1.23.2", first)
            self.assertEqual(base.pip_install.return_value.env.call_args_list[0].args[0]["MLX_ENABLE_TF32"], "0")
        self.assertEqual(packages, [packages[0]] * 3)

    def test_tensor_float_override_is_required_before_cuda_initialization(self):
        import os
        for key in worker.FP32_ENV:
            with patch.dict(os.environ, dict(worker.FP32_ENV, **{key: "1"})):
                with self.assertRaisesRegex(RuntimeError, "FP32"):
                    worker.gpu_device("H100!")

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(worker, "MOUNT", self.root))
        self.enterContext(patch.object(worker, "CACHE", self.root / "cache"))
        self.until = time.time() + 100
        self.fleet = dict(gpu="A100-40GB", mode="ordinary", workers=4, final_s=10)
        self.inventory = {f"{phase}.json": dict(sha256=phase) for phase in ("screen", "final")}

    def test_transport_cache_deadline_and_hashes(self):
        shards = []
        for i in range(2):
            name = f"shard{i:02d}.npz"
            raw = bytes([i]) * 8
            (self.root / (name + ".gz")).write_bytes(gzip.compress(raw))
            shards.append(dict(file=name, sha256=sha(raw)))
        for name in ("dev.npz", "reference.safetensors", "reference.npz"):
            (self.root / name).write_bytes(b"data")
        save(self.root / "manifest.json", dict(shards=shards))
        inv = {f.name: dict(sha256=digest(f), bytes=f.stat().st_size) for f in self.root.iterdir()}
        folder = worker.stage(inv, 2, self.until)
        self.assertEqual(digest(folder / shards[0]["file"]), shards[0]["sha256"])
        (self.root / "shard00.npz.gz").unlink()
        self.assertEqual(worker.stage(inv, 2, self.until), folder)
        (self.root / "dev.npz").write_bytes(b"oops")
        with self.assertRaisesRegex(ValueError, "changed"):
            worker.verified(inv, "dev.npz")
        with self.assertRaises(ValueError):
            worker.verified(inv, "../file")
        with self.assertRaises(TimeoutError):
            worker.gpu({}, inv, time.time() - 1)
        with self.assertRaises(TimeoutError):
            worker.grade("probe", None, None, inv, time.time() + 7200)

    def test_code_bundle_and_pilot_required(self):
        out = self.root / "code"
        stamp = runner.sources(runner.ROOT, out)
        self.assertTrue((out / "gep/models/echo.py").is_file())
        self.assertTrue((out / "benchmarks/models/rev2_sprint.py").is_file())
        self.assertTrue(all(p.suffix in (".py", ".txt") for p in out.rglob("*") if p.is_file()))
        details = dict(stage="pilot", source=stamp, changed_games=0, cpu_s=10,
                       reports={"A100-40GB": measured("A100-40GB", 100.)})
        path = self.root / "result.json"
        save(path, details)
        self.assertEqual(runner.selected(self.root, stamp, 30)["workers"], 8)
        with self.assertRaises(ValueError):
            runner.selected(self.root, "other", 30)
        path.write_text(json.dumps(dict(details, changed_games=1)))
        with self.assertRaises(ValueError):
            runner.selected(self.root, stamp, 30)
        with self.assertRaises(SystemExit), patch("sys.stderr", StringIO()):
            runner.main(["--work", str(self.root), "--stage", "sprint", "--execute"])

    def test_replay_failure_preserves_gpu_report_without_approving_a_run(self):
        report = dict(metrics={"speed": 1.})
        workers = {"H100!": Mock(return_value=report)}
        grader = Mock(side_effect=ConnectionError("CPU results unavailable"))
        with self.assertRaisesRegex(ConnectionError, "unavailable"), patch.object(runner, "plan") as plan:
            runner.race(self.root, self.root, workers, grader, {}, 30)
        plan.assert_not_called()
        self.assertEqual(read(self.root / "H100.json"), report)
        self.assertFalse((self.root / "result.json").exists())

    def test_stop_before_and_during_a_cloud_call(self):
        stop = self.root / "STOP"
        f = Mock()
        invoke = runner.controlled(f, [stop])
        stop.touch()
        with self.assertRaises(InterruptedError):
            invoke(self.until)
        f.spawn.assert_not_called()
        stop.unlink()
        call = f.spawn.return_value
        call.get.side_effect = [TimeoutError(), "ok"]
        self.assertEqual(invoke(self.until), "ok")
        call.cancel.assert_not_called()

        def pending(timeout):
            stop.touch()
            raise TimeoutError

        call.get.side_effect = pending
        with self.assertRaises(InterruptedError):
            invoke(self.until)
        call.cancel.assert_called_once_with(terminate_containers=True)

    def test_output_integrity(self):
        job = dict(variant="echo", mode="ordinary", seed=1, blend=.8, positions=1_000_000)
        manifest = dict(shards=[{}, {}], dev="dev")
        record = dict(**job, inference="rev2", size="blunder", params=469142, steps=1954, batch=512,
                      warmup=256, precision="bf16", optimizer="muon", passes=2, shards=manifest["shards"],
                      dev_sha256="dev", weights_sha256=sha(b"model"), predictions_sha256=sha(b"pred"))
        files = {"model.json": json.dumps(record).encode(), "model.safetensors": b"model",
                 "predictions.npz": b"pred"}
        reply = dict(job=job, files=files, metrics=dict(weights=record["weights_sha256"]))
        self.assertEqual(arena.save_fit(self.root / "ok", reply, job, manifest), record)
        files["model.safetensors"] = b"wrong"
        with self.assertRaisesRegex(ValueError, "Damaged"):
            arena.save_fit(self.root / "bad", reply, job, manifest)
        with self.assertRaisesRegex(ValueError, "Wrong job"):
            arena.save_fit(self.root / "bad", reply, dict(job, seed=2), manifest)

    def test_book_transfer_checks_teacher_auxiliary_and_intermediate_exports(self):
        job = dict(size="book", variant="echo", mode="ordinary", seed=51, blend=.8,
                   positions=10_000_000, snapshots=[1_000_000], labels_sha256=sha(b"labels"),
                   teacher_export=next(iter(EXPORTS)), auxiliary="regret")
        shards = [dict(file=f"shard{i:02d}.npz", rows=500_000, sha256=sha(bytes([i]))) for i in range(20)]
        manifest = dict(shards=shards, dev="dev")
        spec = dict(job, inference="rev2", params=982214, steps=19540, batch=512, warmup=256,
                    precision="bf16", optimizer="muon", passes=2, shards=shards, dev_sha256="dev",
                    auxiliary_weight=.25, training_params=982247)
        spec.pop("mode")
        note = dict(spec, positions=1_000_000, steps=1954, shards=shards[:2], dev={"loss": 2.},
                    schedule_positions=job["positions"], schedule_steps=19540, weights_sha256=sha(b"early"))
        base = self.root / "worker"
        prefix = base / "at-1000000"
        prefix.mkdir(parents=True)
        save(prefix / "model.json", note)
        (prefix / "model.safetensors").write_bytes(b"early")
        curve = [dict(positions=500000 * i, step=977 * i) for i in range(1, 21)]
        curve[1].update(dev=note["dev"], snapshot_sha256=digest(prefix / "model.json"))
        record = dict(spec, dev={"loss": 1.}, curve=curve, weights_sha256=sha(b"model"),
                      predictions_sha256=sha(b"pred"), train_s=1., last_session_s=2.)
        save(base / "model.json", record)
        (base / "model.safetensors").write_bytes(b"model")
        (base / "predictions.npz").write_bytes(b"pred")
        files, snapshots = worker.artifacts(base, job["snapshots"])
        reply = dict(job=job, files=files, snapshots=snapshots, metrics=dict(weights=record["weights_sha256"]))
        dest = self.root / "saved"
        self.assertEqual(arena.save_fit(dest, reply, job, manifest), record)
        self.assertEqual(read(dest / "at-1000000/model.json"), note)
        self.assertNotIn("snapshots", read(dest / "cost.json"))
        for change in (dict(labels_sha256=sha(b"other")), dict(size="blunder"),
                       dict(auxiliary="regret_shuffled"), dict(training_params=982214)):
            files["model.json"] = json.dumps(dict(record, **change)).encode()
            with self.assertRaisesRegex(ValueError, "Different training"):
                arena.save_fit(self.root / "bad", reply, job, manifest)
        files["model.json"] = json.dumps(record).encode()
        snapshots["1000000"]["model.safetensors"] = b"altered"
        with self.assertRaisesRegex(ValueError, "snapshot"):
            arena.save_fit(self.root / "bad", reply, job, manifest)
        self.assertFalse((self.root / "bad").exists())

    def test_full_schedule_and_early_exit(self):
        def fit(job, *args):
            blob = json.dumps(job).encode()
            return dict(metrics=dict(fit_s=.1), job=job, files={"model.json": blob, "model.safetensors": b""})

        def store(folder, result, job, manifest):
            return dict(seed=job["seed"], weights_sha256="model")

        def play(stage, first, second, *_):
            player = json.loads(first["model.json"])
            self.assertEqual(stage, player["stage"])
            if second:
                rival = json.loads(second["model.json"])
                self.assertEqual(rival["variant"], "echo")
                self.assertEqual(rival["seed"], player["seed"])
            score = .56 if second and player["variant"] == "registers" else .5
            return dict(summary=dict(observed_score_bounds=[score, score]))

        with patch.object(arena, "save_fit", side_effect=store) as trained, \
                patch.object(arena, "save_games") as games, \
                patch("benchmarks.reporting.rev2_comparison.check_match"):
            result = arena.tournament(self.root, self.fleet, {}, self.inventory, self.until, fit, play)
            self.assertEqual(result["replicated"], "registers")
            self.assertEqual((trained.call_count, games.call_count), (32, 60))
            self.assertEqual(read(self.root / "final/matrix.json")["jobs"]["echo-80-6311"]["seed"], 6311)
            result = arena.tournament(self.root / "short", dict(self.fleet, final_s=180), {},
                                      self.inventory, self.until, fit, play)
            self.assertIn("Insufficient", result["stop"])
            self.assertFalse((self.root / "short/final").exists())
