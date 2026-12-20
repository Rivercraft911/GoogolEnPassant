from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.evaluation.rev2_matches import L1, digest, save
from benchmarks.training import rev2_scale_pair as study


class MatchedScaleTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        panel = self.folder / "dev.npz"
        panel.write_bytes(b"sanitized panel")
        self.enterContext(patch.multiple(study, BLOCKS=6, BLOCK=17, BATCH=8, TRAIN_DEV=digest(panel)))
        req = dict(selection="index", dev=study.TRAIN_DEV, teacher=L1,
                   batch=64, format=1)
        src = self.folder / "request.json"
        save(src, req)
        self.shards, self.checks = [], []
        for i in range(6):
            p = self.folder / f"shard{i:03d}.npz"
            p.write_bytes(bytes([i]))
            self.shards.append(dict(index=i, sha256=digest(p), bytes=1, rows=17, file=p.name,
                                    teacher=L1, request=digest(src)))
            self.checks.append(dict(file=p.name, rows=17, checked=17, flips=0, max_error=1e-6))
        m = self.folder / "manifest6.json"
        save(m, dict(req, request=digest(src), shards=self.shards))
        self.manifest = digest(m)

    def verify(self):
        a = self.folder / "verified6-cpu.json"
        save(a, dict(manifest=self.manifest, device="cpu", checks=self.checks))
        return study.verify_inputs(self.folder, self.manifest, "index", digest(a), "cpu", lambda: None)

    def test_same_prefix_and_budget(self):
        src = self.verify()
        p = study.pair(src["shards"], "book", 7101)
        self.assertEqual(p["common"]["steps"], 18)
        self.assertEqual(p["common"]["positions"], 102)
        self.assertEqual(p["common"]["snapshots"], [34, 68])
        self.assertEqual(p["arms"]["fresh"]["blocks"], list(range(6)))
        self.assertEqual(p["arms"]["replay"]["blocks"], [0, 1, 0, 1, 0, 1])
        self.assertEqual(p["arms"]["replay"]["bytes"], 2)
        self.assertEqual(len(set(p["order_sha256"])), 6)
        self.assertEqual(p, study.pair(src["shards"], "book", 7101))
        other = study.pair(src["shards"], "book", 7102)
        self.assertNotEqual(p["order_sha256"], other["order_sha256"])

    def test_reject_different_panel(self):
        (self.folder / "dev.npz").write_bytes(b"panel with additional source data")
        with self.assertRaisesRegex(ValueError, "digest"):
            self.verify()

    def test_fail_on_changed_data(self):
        p = self.folder / "shard003.npz"
        p.write_bytes(bytes([0]))
        with self.assertRaisesRegex(ValueError, "digest"):
            self.verify()

    def test_wrong_audit_digest(self):
        self.verify()
        with self.assertRaisesRegex(ValueError, "digest"):
            study.verify_inputs(self.folder, self.manifest, "index", "unrelated", "cpu", lambda: None)

    def test_shorter_verified_budget_uses_its_own_audit(self):
        base = self.verify()
        p = self.folder/"manifest2.json"
        a = self.folder/"verified2-cpu.json"
        save(p, dict(base, shards=base["shards"][:2]))
        save(a, dict(manifest=digest(p), device="cpu", checks=self.checks[:2]))
        record = study.verify_inputs(self.folder, digest(p), "index", digest(a), "cpu",
                                     lambda: None, blocks=2)
        self.assertEqual(record["shards"], self.shards[:2])
        with self.assertRaisesRegex(ValueError, "positive block"):
            study.verify_inputs(self.folder, digest(p), "index", digest(a), "cpu", lambda: None, blocks=0)

    def test_incomplete_audit(self):
        self.checks[2]["flips"] = 1
        with self.assertRaisesRegex(ValueError, "teacher comparison"):
            self.verify()

    def test_unique_source_before_explicit_replay(self):
        with self.assertRaises(ValueError):
            study.visits(self.shards * 2, 3)
        with self.assertRaises(ValueError):
            study.visits(self.shards, -1)
        with self.assertRaises(ValueError):
            study.pair(self.shards[::-1], "blunder", 7102)
        self.shards[0]["rows"] -= 1
        with self.assertRaises(ValueError):
            study.visits(self.shards, 3)


if __name__ == "__main__":
    unittest.main()
