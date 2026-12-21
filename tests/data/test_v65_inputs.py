from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
import os

from benchmarks.data import v65_inputs as inputs


class InputChecks(TestCase):
    def setUp(self):
        shards = [dict(file=f"shard{i:03d}.npz", index=i, sha256=f"{i:064x}", teacher=inputs.L1,
                       rows=inputs.BLOCK, request="r", seconds=91., preparation_s=100., bytes=1000)
                  for i in range(inputs.COUNT)]
        self.full = dict(shards=shards, request="r", selection="mask")
        self.prior = dict(self.full, shards=deepcopy(shards[:inputs.OLD]))
        self.proof = dict(checks=[dict(file=s["file"], rows=s["rows"], checked=256,
                                       flips=0, max_error=0.) for s in shards])

    def check(self):
        return inputs.check_extension(self.prior, self.full, self.proof)

    def test_only_new_work_is_charged(self):
        result = self.check()
        self.assertEqual((result["new_labels"], result["positions"]), (120_000_000, 180_000_000))
        self.assertEqual((result["checked"], result["compressed_bytes"]), (92160, 360000))
        self.assertEqual((result["new_bytes"], result["new_preparation_s"]), (240000, 24000))

    def test_changed_source_and_repeated_target(self):
        for index, field, value in [(119, "bytes", 7), (121, "sha256", "0"*64),
                                    (120, "index", 121), (359, "teacher", "other"),
                                    (123, "preparation_s", float("inf")), (200, "rows", 1)]:
            with self.subTest(index=index, field=field):
                part = self.full["shards"][index]
                old = part[field]
                part[field] = value
                with self.assertRaises(ValueError):
                    self.check()
                part[field] = old
        self.full["selection"] = "other"
        with self.assertRaises(ValueError):
            self.check()

    def test_incomplete_or_bad_audit(self):
        for key, value in (("flips", 1), ("max_error", .00002), ("max_error", float("nan")), ("checked", 0)):
            item = self.proof["checks"][-1]
            old = item[key]
            item[key] = value
            with self.assertRaises(ValueError):
                self.check()
            item[key] = old
        self.proof["checks"].pop()
        with self.assertRaises(ValueError):
            self.check()

    def test_local_stop_without_side_effects(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            (work/"v65").mkdir()
            (work/"v65/STOP").touch()
            with self.assertRaises(SystemExit):
                inputs.run(work)
            self.assertFalse((work/"v65/inputs").exists())

    @skipUnless(os.getenv("V65_WORK"), "Requires the verified V64 prefix")
    def test_real_receipts(self):
        prior, request = inputs.plan(Path(os.environ["V65_WORK"]).resolve())
        self.assertEqual(len(prior["shards"]), 120)
        self.assertEqual(request["positions"], 180_000_000)
        self.assertEqual(request["teacher"], inputs.L1)
