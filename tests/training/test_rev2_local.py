"""Mac controller tests with synthetic archives and an untrained CPU checkpoint."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_bt4 import ENCODING, EXPORTS
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.models.rev2 import build
from benchmarks.training import rev2_local as local


class LocalTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.enterContext(redirect_stdout(StringIO()))
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.work / "v63/mac"
        self.path = self.work / "jobs.json"
        self.argv = ["--work", str(self.work), "--out", str(self.out), "--jobs", str(self.path)]
        self.job = dict(size="book", seed=6321, positions=5_000_000, variant="echo",
                        blend=.8, teacher="l1", snapshots=[1_000_000], method="fade")
        self.archive = dict(self.job, blend=0, teacher="archive", method="raw")
        self.path.write_text(json.dumps(dict(control=self.archive, student=self.job)))
        self.dev = self.work / "v59/panel/dev.npz"
        self.dev.parent.mkdir(parents=True)
        np.savez(self.dev, score=[1.], original=True)
        self.manifest = self.work / "v61/data/manifest20.json"
        self.manifest.parent.mkdir(parents=True)
        self.entries = []
        for i in range(20):
            path = self.manifest.parent / f"shard{i:02d}.npz"
            np.savez(path, count=np.array([2], np.uint8), marker=i)
            stamp = digest(path)
            self.entries.append(dict(file=path.name, rows=500_000, sha256=stamp, teacher=local.L1))
            save(path.parent / f"audit{i:02d}.json",
                 dict(source=stamp, protected=list(local.PROTECTED.values()), checker=1))
        save(self.manifest, dict(shards=self.entries, dev=digest(self.dev)))
        self.enterContext(patch.object(local, "MANIFEST", digest(self.manifest)))
        self.require_metal = local.metal
        self.metal = self.enterContext(patch.object(local, "metal"))
        self.enterContext(patch.object(mx, "clear_cache"))
        self.fit = self.enterContext(patch.object(local.rev2, "fit", side_effect=self.fake_fit))
        self.init = "same"
        self.order = ""

    def fake_fit(self, manifest, dev, folder, *, check, **kwargs):
        """Write only a synthetic result. The caller verifies the real on-disk formats."""
        self.assertEqual((manifest, dev), (self.manifest, self.dev))
        self.assertEqual((kwargs["batch"], kwargs["warmup"]), (512, 256))
        self.assertNotIn("label_manifest", kwargs)
        self.assertNotIn("labels_sha256", kwargs)
        with self.assertRaises(BlockingIOError), local.trainer_lock(self.work):
            self.fail("Trainer lock not held")
        check()
        folder.mkdir(exist_ok=True)
        weights = folder / "model.safetensors"
        build("book", "echo").save_weights(str(weights))
        stats = dict(hits=1, ce=1.)
        shards, panel = local.rev2.select(manifest, kwargs["positions"])
        steps = 977 * len(shards)
        row = {k: kwargs[k] for k in ("size", "seed", "positions", "variant", "batch", "warmup",
                                     "blend", "snapshots")}
        row.update(shards=shards, init=self.init, steps=steps, passes=2, inference="rev2", params=982214,
                   mlx=mx.__version__, dev_sha256=panel, optimizer="muon", precision="bf16",
                   weights_sha256=digest(weights), dev=stats)
        curve = [dict(positions=(i+1)*500_000, step=(i+1)*977, order=self.order + str(i), dev=stats)
                 for i in range(len(shards))]
        if kwargs["method"] == "fade":
            row["teacher_adjustment"] = "fade"
            for i, point in enumerate(curve):
                point["teacher_share"] = local.rev2.teacher_share(row["blend"], "fade", i*500_000,
                                                                 500_000, row["positions"])
        for mark in row["snapshots"]:
            snap = folder / f"at-{mark}"
            snap.mkdir()
            (snap / "model.safetensors").hardlink_to(weights)
            n = mark // 500_000
            save(snap / "model.json", dict(row, schedule_positions=row["positions"], schedule_steps=steps,
                                            positions=mark, steps=n*977, shards=shards[:n]))
            curve[n-1]["snapshot_sha256"] = digest(snap / "model.json")
        np.savez(folder / "predictions.npz", loss=[1.], hit=[True])
        row.update(predictions_sha256=digest(folder / "predictions.npz"), curve=curve)
        save(folder / "model.json", row)
        return row

    def test_dry_plan_and_mixed_size_or_horizon(self):
        local.main(self.argv)
        self.assertFalse(self.out.exists())
        for override in (dict(size="blunder"), dict(positions=10_000_000)):
            self.path.write_text(json.dumps(dict(a=self.job, b=dict(self.job, **override))))
            with self.assertRaisesRegex(ValueError, "one size"):
                local.main(self.argv)
        self.path.write_text(json.dumps(dict(a=self.job)))
        with self.assertRaisesRegex(ValueError, "label-manifest"):
            local.main(self.argv + ["--label-manifest", str(self.path)])
        self.path.write_text(json.dumps(dict(a=dict(self.job, positions=10_000_000))))
        request = local.prepare(self.work, self.path, None, Mock())
        self.assertEqual(len(request["shards"]), 20)
        self.assertEqual(request["dev_sha256"], digest(self.dev))
        self.assertEqual(request["jobs"]["a"]["mode"], "ordinary")
        self.assertEqual(request["jobs"]["a"]["gpu"], "metal")
        self.dev.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            local.main(self.argv + ["--execute"])
        self.metal.assert_not_called()
        self.fit.assert_not_called()

    def test_local_stop_and_busy_trainer(self):
        for path in (self.work / "v27/control/STOP", self.work / "v63/control/STOP", self.out / "STOP"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            with self.assertRaises(InterruptedError):
                local.main(self.argv + ["--execute"])
            path.unlink()
        with local.trainer_lock(self.work), self.assertRaises(BlockingIOError):
            local.main(self.argv + ["--execute"])
        self.metal.assert_not_called()
        self.fit.assert_not_called()

    def test_no_metal_fallback(self):
        self.metal.side_effect = self.require_metal
        with patch.object(mx.metal, "is_available", return_value=False), \
                patch.object(mx, "set_default_device") as device, self.assertRaisesRegex(RuntimeError, "Metal"):
            local.main(self.argv + ["--execute"])
        self.fit.assert_not_called()
        device.assert_not_called()

    def test_atomic_stop_resume_and_final_verification(self):
        argv = [*self.argv, "--execute"]
        pending = self.out / ".pending/student"
        models = self.out / "models"

        def stop(manifest, dev, folder, **options):
            if folder == pending:
                folder.mkdir()
                save(folder / "progress.json", dict(committed=1))
                (self.out / "STOP").touch()
                options["check"]()
            return self.fake_fit(manifest, dev, folder, **options)

        self.fit.side_effect = stop
        with self.assertRaises(InterruptedError):
            local.main(argv)
        self.assertTrue((models / "control/local.json").is_file())
        self.assertFalse((models / "student").exists())
        self.assertFalse((self.out / "result.json").exists())
        self.assertEqual(read(pending / "progress.json"), dict(committed=1))
        (self.out / "STOP").unlink()
        self.fit.side_effect = self.fake_fit
        local.main(argv)
        local.main(argv)
        self.assertEqual(self.fit.call_count, 3)
        self.assertFalse(pending.exists())
        self.assertFalse((models / "student/cost.json").exists())
        self.assertEqual(read(models / "student/progress.json"), dict(committed=1))
        self.assertEqual(read(self.out / "result.json")["models"],
                         {name: digest(models / name / "model.json") for name in ("student", "control")})
        self.path.write_text(json.dumps(dict(student=self.job)))
        with self.assertRaisesRegex(ValueError, "Different existing"):
            local.main(argv)
        self.path.write_text(json.dumps(dict(control=self.archive, student=self.job)))
        (models / "student/at-1000000/model.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "snapshot"):
            local.main(argv)
        self.assertEqual(self.fit.call_count, 3)

    def mismatch(self, field, message):
        def mismatch(*args, **options):
            if options["blend"]:
                setattr(self, field, "different")
            return self.fake_fit(*args, **options)
        self.fit.side_effect = mismatch
        with self.assertRaisesRegex(ValueError, message):
            local.main(self.argv + ["--execute"])
        self.assertFalse((self.out / "models/student").exists())
        self.assertFalse((self.out / "result.json").exists())

    def test_wrong_initialization_fails_before_publication(self):
        self.mismatch("init", "Unmatched init")

    def test_wrong_order_fails_before_publication(self):
        self.mismatch("order", "Different training order")

    def test_bt4_pinned_only_on_external_arm(self):
        self.path.write_text(json.dumps(dict(bt4=dict(self.job, teacher="bt4", auxiliary="regret"),
                                             control=self.archive, l1=self.job)))
        with self.assertRaisesRegex(ValueError, "label-manifest"):
            local.main(self.argv)
        # Use a single board in place of each complete training shard.
        shards = [dict(file=r["file"], sha256=r["sha256"], rows=1) for r in self.entries[:10]]
        export = next(k for k, v in EXPORTS.items() if v == "f16")
        items = []
        for i, s in enumerate(shards):
            path = self.work / f"bt4-{i:02d}.npz"
            np.savez(path, encoding=ENCODING, export=export, source=s["sha256"], rows=1,
                     probabilities=np.array([.6, .4], dtype=np.float32))
            items.append(dict(source_sha256=s["sha256"], file=path.name, sha256=digest(path),
                              rows=1, export=export))
        labels = self.work / "bt4.json"
        local.labels.publish(labels, export, items, shards)
        with patch.object(local.rev2, "select", return_value=(shards, digest(self.dev))), \
                patch.object(local, "BLOCK", 1), patch.object(local, "validate") as validate:
            jobs = local.prepare(self.work, self.path, labels, Mock())
            validate.assert_called_once_with(self.work / "v63")
            self.fit.side_effect = None
            for name, job in jobs["jobs"].items():
                local.train(self.work, self.out, jobs, job, labels, Mock())
                kwargs = self.fit.call_args.kwargs
                if name == "bt4":
                    self.assertEqual(kwargs["label_manifest"], labels)
                    self.assertEqual(kwargs["labels_sha256"], digest(labels))
                    self.assertEqual(kwargs["auxiliary"], "regret")
                else:
                    self.assertNotIn("label_manifest", kwargs)
                    self.assertNotIn("labels_sha256", kwargs)
            path.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "teacher file"):
                local.prepare(self.work, self.path, labels, Mock())
