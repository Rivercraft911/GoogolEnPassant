import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from benchmarks.reporting import v64_ready as ready


class ReadinessTest(TestCase):
    def test_one_source_can_span_the_cache_boundary(self):
        batches = [[[0, 0, 2], [1, 0, 1]], [[1, 1, 4]], [[1, 4, 5], [2, 0, 2]]]
        self.assertEqual(ready.source_parts(batches, 1), [1, 2])
        for skip in (-1, 3, 1.0):
            with self.assertRaises(ValueError):
                ready.source_parts(batches, skip)

    def test_source_check_detects_replacement(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            a = folder / "part00.npz"
            a.write_bytes(b"xyz")
            row = dict(file=a.name, rows=ready.BLOCK, bytes=3, sha256=ready.digest(a))
            self.assertEqual(ready.verify_source(folder, row), 3)
            a.write_bytes(b"abc")
            with self.assertRaises(ValueError):
                ready.verify_source(folder, row)
            with self.assertRaises(ValueError):
                ready.verify_source(folder, dict(row, file="../other.npz"))

    def test_only_labels_carry_forward(self):
        rows = [dict(rows=ready.BLOCK, bytes=94, seconds=100, preparation_s=120)]
        times = dict(labeled=ready.BLOCK, teacher_s=100, preparation_including_teacher_s=120)
        result = ready.estimate(3*ready.BLOCK, rows, times, 2500)
        self.assertEqual(result["remaining"], 1_000_000)
        self.assertEqual(result["additional_bytes"], 188)
        self.assertEqual(result["teacher_s"], 200)
        self.assertEqual(result["preparation_including_teacher_s"], 240)
        self.assertEqual(result["from_scratch_s"], 600)
        self.assertEqual(result["updates"], 3*977)
        for changes in [dict(teacher_s=101), dict(labeled=0), dict(preparation_including_teacher_s=50)]:
            with self.assertRaises(ValueError):
                ready.estimate(3*ready.BLOCK, rows, dict(times, **changes), 2500)
        for rate in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                ready.estimate(3*ready.BLOCK, rows, times, rate)

    @skipUnless(os.getenv("V64_READY_WORK"), "Requires the original archive and verified 60M cache")
    def test_full_inventory(self):
        expected = json.loads((ready.RESULTS / "v64-ready.json").read_text())
        self.assertEqual(ready.audit(Path(os.environ["V64_READY_WORK"]).resolve()), expected)
