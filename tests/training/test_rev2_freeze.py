"""Synthetic 20-shard contracts. No training, network access or real evaluation cases."""
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.data import rev2_labels as labels
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import rev2_gate as gate
from benchmarks.training import rev2_confirm as confirm, rev2_freeze as freeze
from benchmarks.training.rev2_accel import MODES


class FreezeTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory())) / "work"
        self.root = self.work / "v61"
        self.out = self.work / "v63/freeze"
        self.contract = self.out / "contract.json"
        self.fleet = self.work / "v63/fleet"
        for folder in ("v61/data", "v61/suites", "v61/summaries", "v61/openings", "v59/panel",
                       "v62/transfer", "labels", "pilot", "../releases/v1.0.0"):
            (self.work / folder).mkdir(parents=True)
        self.export = next(iter(labels.EXPORTS))
        self.enterContext(patch.object(freeze.fleet, "calibrated", return_value=("contiguous", self.export)))
        save(self.work / "pilot/result.json", {"synthetic": True})
        for size in gate.SEEDS:
            path = self.work.parent / "releases/v1.0.0" / (size + ".safetensors")
            path.write_bytes(size.encode())
            save(path.with_suffix(".json"), dict(weights_sha256=digest(path)))
        # The opening manifest exists, but the actual books do not.
        splits = {k: dict(sha256=hashlib.sha256(k.encode()).hexdigest(), count=n) for k, n in freeze.SIZES.items()}
        save(self.root / "openings/manifest.json", dict(splits=splits))
        suites = self.root / "suites/manifest.json"
        save(suites, {})
        self.enterContext(patch.object(gate, "SUITES", digest(suites)))
        save(self.root / "summaries/suite-check.json", dict(manifest=gate.SUITES))
        self.dev = self.work / "v59/panel/dev.npz"
        self.slim = self.work / "v62/transfer/dev.npz"
        self.fields = {k: np.array([i]) for i, k in enumerate(gate.DEV_FIELDS)}
        np.savez(self.dev, **self.fields, source=[0])
        np.savez(self.slim, **self.fields)
        self.shards = [dict(file=f"shard{i:02d}.npz", sha256=str(i), rows=500000) for i in range(20)]
        original = self.root / "data/manifest20.json"
        save(original, dict(dev=digest(self.dev), shards=[dict(s, teacher=gate.L1) for s in self.shards]))
        self.enterContext(patch.object(gate, "MANIFEST", digest(original)))
        self.transport = self.slim.parent / "manifest-20.json"
        save(self.transport, dict(source=gate.MANIFEST, dev=digest(self.slim), shards=self.shards))
        self.labels = self.work / "labels/bt4.json"
        items = []
        for i, s in enumerate(self.shards):
            p = self.labels.parent / f"bt4-{i:02d}.npz"
            p.write_bytes(f"labels-{i}".encode())
            items.append(dict(file=p.name, sha256=digest(p), source_sha256=s["sha256"],
                              export=self.export, rows=s["rows"]))
        save(self.labels, dict(labels.identity(self.export), shards=items))
        self.jobs = self.work / "plan.json"
        dev = dict(variant="echo", size="blunder", positions=5000000, seed=6351, blend=.8)
        save(self.jobs, dict(regret=dict(dev, teacher="bt4", auxiliary="regret"),
                             solo=dict(dev, teacher="l1", auxiliary="regret"), plain=dict(dev, teacher="bt4")))
        self.args = ["--work", str(self.work), "--out", str(self.out), "--jobs", str(self.jobs),
                     "--selection", str(self.jobs), "--decision", "Repeated direct wins with both matched controls",
                     "--blunder-gpu", "B200", "--pilot", str(self.work / "pilot"),
                     "--nominee", "regret", "--label-manifest", str(self.labels)]

    def freeze(self):
        freeze.main([*self.args, "--write"])
        self.spec = read(self.contract)
        self.stamp = digest(self.contract)
        self.matrix = freeze.fleet.matrix(self.out / "jobs-blunder.json", "B200", "contiguous")
        for job in self.matrix.values():
            if job["teacher"] == "bt4":
                job.update(labels_sha256=digest(self.labels), teacher_export=self.export)
        self.fleet.mkdir()
        files = {"manifest.json": self.transport, "dev.npz": self.slim, "bt4.json": self.labels}
        inventory = {k: dict(sha256=digest(v)) for k, v in files.items()}
        save(self.fleet / "request.json", dict(source=gate.WORKER, gpu="B200", jobs=self.matrix,
             pilot=digest(self.work / "pilot/result.json"), inventory=inventory))

    def publish(self, size, seed, arm, **changes):
        folder = self.root / "runs/confirm" / f"{size}-{arm}-{seed}"
        folder.parent.mkdir(parents=True, exist_ok=True)
        if size == "blunder":
            folder.symlink_to(self.fleet / "models" / folder.name)
            folder = folder.resolve()
        folder.mkdir(parents=True)
        weights = folder / "model.safetensors"
        weights.write_bytes(folder.name.encode())
        curve = [dict(positions=i * 500000, step=i * 977, order=str(i)) for i in range(1, 21)]
        for mark in gate.SNAPSHOTS:
            child = folder / f"at-{mark}"
            child.mkdir()
            (child / weights.name).write_bytes(weights.read_bytes())
            save(child / "model.json", dict(weights_sha256=digest(weights)))
            curve[mark // 500000 - 1]["snapshot_sha256"] = digest(child / "model.json")
        np.savez(folder / "predictions.npz", hit=[True], loss=[.5])
        row = dict(**gate.SCHEDULE, size=size, seed=seed, variant="echo", inference="rev2", passes=2,
                   params=469142 if size == "blunder" else 982214, init=str(seed), mlx="test", curve=curve,
                   train_s=1., dev=dict(hits=1, ce=.5), predictions_sha256=digest(folder / "predictions.npz"),
                   dev_sha256=self.spec["backends"][size]["dev_sha256"], shards=self.shards,
                   snapshots=gate.SNAPSHOTS, weights_sha256=digest(weights), blend=0.)
        if arm == "candidate":
            row.update(auxiliary="regret", auxiliary_weight=.25, training_params=row["params"] + 33,
                       blend=.8, teacher_export=self.export, labels_sha256=digest(self.labels))
        if size == "blunder":
            row["batching"] = MODES["contiguous"]
            save(folder / "cost.json", dict(job=self.matrix[folder.name], device="NVIDIA B200", mlx="test",
                                            metrics=dict(weights=row["weights_sha256"])))
        save(folder / "model.json", dict(row, **changes))
        if size == "blunder":
            save(folder / "receipt.json", {k: digest(folder / k) for k in ("model.json", "cost.json")})
        return folder

    def execute(self, stage="verify", size="blunder", ready=True):
        confirm.execute(self.work, self.contract, stage, [size], False, [], None,
                        contract_sha256=self.stamp, ready=ready)

    def test_fresh_jobs_and_pinned_dispatch(self):
        freeze.main(self.args)
        self.assertFalse(self.out.exists())
        self.freeze()
        self.assertFalse((self.out / "jobs-book.json").exists())
        self.assertEqual(len(self.matrix), 6)
        self.assertEqual({job["seed"] for job in self.matrix.values()}, {6211, 6212, 6213})
        for name, job in self.matrix.items():
            self.assertEqual(job["positions"], 10000000)
            self.assertEqual(job["snapshots"], [1000000, 5000000])
            self.assertEqual(job["teacher"], "archive" if "archive" in name else "bt4")
        with self.assertRaisesRegex(ValueError, "rev2_fleet"):
            self.execute("fit", ready=False)
        with self.assertRaisesRegex(ValueError, "contract-sha256"):
            gate.contract_data(self.contract, None)
        self.contract.write_text(json.dumps(dict(self.spec, decision="revised")))
        with self.assertRaisesRegex(ValueError, "contract-sha256"):
            self.execute()

    def test_mac_dispatch_and_regret_without_bt4(self):
        recipe, teacher = freeze.nominee(self.jobs, "solo", None, self.shards)
        self.assertEqual((recipe["auxiliary_weight"], teacher), (.25, {}))
        self.assertEqual(freeze.nominee(self.jobs, "plain", self.labels, self.shards)[0]["auxiliary"], "none")
        self.freeze()

        def publish(manifest, dev, folder, **kw):
            self.assertEqual((dev, kw["positions"], kw["snapshots"]), (self.dev, 10000000, gate.SNAPSHOTS))
            if "candidate" in folder.name:
                self.assertEqual((kw["label_manifest"], kw["auxiliary_weight"]), (str(self.labels), .25))
            else:
                self.assertFalse(kw["blend"])
                self.assertNotIn("label_manifest", kw)
            self.publish("book", kw["seed"], folder.name.split("-")[1])

        with patch("mlx.core.set_default_device"), patch("benchmarks.training.rev2.fit", side_effect=publish) as fit:
            self.execute("fit", "book", ready=False)
        self.assertEqual(fit.call_count, 6)
        self.execute("verify", "book", ready=False)

    def test_early_receipts_and_complete_grade(self):
        self.freeze()
        self.publish("blunder", 6212, "candidate")
        with patch.object(confirm, "check_match", wraps=confirm.check_match) as match:
            self.execute()
            match.assert_not_called()
            self.publish("blunder", 6212, "archive")
            self.execute()
            match.assert_called_once()
        for seed in (6211, 6213):
            for arm in ("archive", "candidate"):
                self.publish("blunder", seed, arm)
        args = self.work, self.contract, "blunder", self.work / "grade", self.stamp
        with self.assertRaisesRegex(FileNotFoundError, "result.json"):
            gate.grade(*args)
        result = self.fleet / "result.json"
        save(result, dict(request=digest(self.fleet / "request.json"), models={
            name: digest(self.fleet / "models" / name / "model.json") for name in self.matrix}))
        with self.assertRaisesRegex(FileNotFoundError, "openings/blunder.json"):
            gate.grade(*args)
        self.synthetic_grade(args)
        result.write_text(json.dumps(dict(read(result), models={})))
        with self.assertRaisesRegex(ValueError, "fleet result"):
            gate.grade(*args)

    def synthetic_grade(self, args):
        (self.root / "openings/blunder.json").write_bytes(b"blunder")
        guards = self.root / "guards/confirm"
        guards.mkdir(parents=True)
        sample = dict(score=.625, games=512, wins=320, losses=192, draws=0, incomplete=0,
                      observed_score_bounds=[.625, .625], paired_bootstrap_95pct=[.55, .68])
        rows = []
        for seed in gate.SEEDS["blunder"]:
            row = sample.copy()
            for arm in ("candidate", "archive"):
                folder = self.fleet / "models" / f"blunder-{arm}-{seed}"
                info = dict(metadata_sha256=digest(folder / "model.json"),
                            weights_sha256=digest(folder / "model.safetensors"))
                row["candidate" if arm == "candidate" else "opponent"] = info
                save(guards / (folder.name + ".json"), info)
            rows.append(row)

        def aggregate(paths, book, out):
            report = dict(sample, cap=320, opening_families=256, games=1536, wins=960, losses=576, by_run=rows)
            out.mkdir()
            save(out / "summary.json", report)
            return report

        checks = {key: {"synthetic": True} for key in gate.PANELS}
        with patch.object(gate, "aggregate", aggregate), patch.object(gate, "validate", return_value=checks), \
                patch.object(gate, "PANELS", {key: (1, margin) for key, (_, margin) in gate.PANELS.items()}):
            report = gate.grade(*args)
        self.assertTrue(report["passed"])
        self.assertEqual(report["backend"], self.spec["backends"]["blunder"])
        self.assertEqual(len(report["inputs"]), 6)
        for item in report["inputs"]:
            self.assertEqual(item["fleet"]["result"], digest(self.fleet / "result.json"))

    def test_unmatched_pair_and_batching_fail_before_panels(self):
        self.freeze()
        models = {a: self.publish("blunder", 6211, a) for a in ("archive", "candidate")}
        for key, changes, reason in (("archive", dict(init="other"), "Unmatched init"),
                                     ("candidate", dict(batching=MODES["ordinary"]), "batching"),
                                     ("candidate", dict(dev_sha256=digest(self.dev)), "dev_sha256"),
                                     ("archive", dict(snapshots=[]), "snapshots")):
            with self.subTest(reason=reason):
                meta, receipt = models[key] / "model.json", models[key] / "receipt.json"
                before = meta.read_bytes(), receipt.read_bytes()
                meta.write_text(json.dumps(dict(read(meta), **changes)))
                receipt.write_text(json.dumps({**read(receipt), "model.json": digest(meta)}))
                with patch("benchmarks.evaluation.rev2_guardrails.score") as score:
                    with self.assertRaisesRegex(ValueError, reason):
                        self.execute("panels")
                    score.assert_not_called()
                meta.write_bytes(before[0])
                receipt.write_bytes(before[1])

    def test_fleet_recipe_and_receipt_are_required(self):
        self.freeze()
        self.publish("blunder", 6211, "archive")
        path = self.publish("blunder", 6211, "candidate")
        request = self.fleet / "request.json"
        raw = request.read_bytes()
        changed = read(request)
        changed["jobs"][path.name]["auxiliary"] = "regret_shuffled"
        request.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "fleet inputs"):
            self.execute()
        request.write_bytes(raw)
        (path / "receipt.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "receipt"):
            self.execute()

    def test_dev_manifest_and_teacher_integrity(self):
        self.freeze()
        rows = read(self.labels)["shards"][:10]
        self.labels.write_text(json.dumps(dict(read(self.labels), shards=rows)))
        with self.assertRaisesRegex(ValueError, "teacher manifest"):
            self.execute()
        with self.assertRaisesRegex(ValueError, "teacher output"):
            freeze.nominee(self.jobs, "regret", self.labels, self.shards)
        np.savez(self.slim, **dict(self.fields, score=np.array([4.], dtype=np.float32)))
        with self.assertRaisesRegex(ValueError, "transfer manifest"):
            self.execute()
        self.transport.write_text(json.dumps(dict(read(self.transport), dev=digest(self.slim))))
        with self.assertRaisesRegex(ValueError, "array score"):
            self.execute()
