import json
from pathlib import Path
from statistics import mean
import tempfile
import unittest

from benchmarks.reporting import rev2_endpoints as study


class FinishedSchedules(unittest.TestCase):
    def test_reject_partial_schedules_and_other_teachers(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            weights = folder / "model.safetensors"
            weights.write_bytes(b"test")
            digest = study.digest(weights)
            row = dict(seed=6231, weights=digest)
            shards = [{"file": "a"}, {"file": "b"}]
            meta = dict(size="book", variant="echo", params=982214, seed=6231, passes=2,
                        positions=1_000_000, steps=1954, batch=512, warmup=256, optimizer="muon",
                        precision="bf16", blend=.8, weights_sha256=digest, shards=shards)

            def check(**overrides):
                (folder / "model.json").write_text(json.dumps(dict(meta, **overrides)))
                return study.finished(folder, "book", 1, row, shards)

            self.assertEqual(check(), weights)
            for change in (dict(schedule_positions=10_000_000), dict(teacher_adjustment="fade"),
                           dict(labels_sha256="other"), dict(shards=shards[::-1]), dict(steps=1900),
                           dict(auxiliary="regret"), dict(seed=6232), dict(blend=1.)):
                with self.assertRaises(ValueError):
                    check(**change)
            weights.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                check()

    def test_published_runs_reproduce_original_unseen_means(self):
        result = study.read(study.RESULTS / "v63-endpoint-loss.json")
        for key, expected in result["sources"].items():
            name = key if key.startswith("v61-") else "v63-" + key
            self.assertEqual(study.digest(study.RESULTS / (name + ".json")), expected)
        original = study.read(study.RESULTS / "v63-size-generalization.json")
        plan = study.read(study.RESULTS / "v63-size-plan.json")
        self.assertEqual(result["boards"], 8192)
        self.assertEqual(result["teacher"], original["teacher"])
        self.assertEqual(set(result["results"]), set(study.SEEDS))
        for size, marks in result["results"].items():
            self.assertEqual({int(k): tuple(r["seed"] for r in v) for k, v in marks.items()},
                             study.SEEDS[size])
            confirmed = {r["weights"] for r in plan["players"][size]["10"]}
            matched = [r["kl"] for r in marks["10"] if r["weights"] in confirmed]
            self.assertEqual(len(matched), 3)
            self.assertAlmostEqual(mean(matched), original["results"][size]["kl"]["10"][study.PANEL], 6)
            for runs in marks.values():
                for row in runs:
                    self.assertAlmostEqual(row["ce"], row["kl"] + result["target_entropy"])
