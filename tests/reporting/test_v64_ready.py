import json
import math
import os
from functools import partial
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

    @skipUnless(os.getenv("V64_READY_WORK"), "Requires the retained Book optimizer at 45M")
    def test_restore_before_decay_on_long_schedule(self):
        """Check the same-seed option on CPU without fitting or loading any new boards."""
        import mlx.core as mx
        import numpy as np
        from benchmarks.training import rev2, rev2_prefix, v64_late
        from gep.training.scale_core import make_optimizer

        work = Path(os.environ["V64_READY_WORK"]).resolve()
        control, _, _ = v64_late.inputs(work)
        c = control.row
        boundary = c["curve"][c["prefix_blocks"]-1]
        state = rev2.checked(control.weights.parent/"prefix.safetensors", boundary["prefix_state_sha256"])
        steps = (ready.TARGET//ready.BLOCK) * math.ceil(ready.BLOCK/c["batch"])
        cut = 3*steps//4
        self.assertEqual((c["variant"], c["seed"], steps, cut), ("echo", 6411, 351720, 263790))
        self.assertEqual(boundary["positions"], 45_000_000)
        rev2_prefix.check_rates(c["steps"], steps, c["warmup"])
        with mx.stream(mx.cpu):
            trainer = rev2.Trainer(c["variant"], c["seed"], steps, c["optimizer"], c["precision"],
                                   c["warmup"], model_factory=partial(rev2.build, "book", "echo"),
                                   resume=state)
            rev2_prefix.restore(trainer, boundary)
            self.assertEqual((trainer.model.passes, trainer.size, trainer.step_number), (2, 982214, 87930))
            fresh = make_optimizer(c["optimizer"], steps, c["warmup"])
            indices = mx.arange(steps+1, dtype=mx.uint64)
            for actual, expected in zip(trainer.opt.optimizers, fresh.optimizers, strict=True):
                rates = np.asarray(actual._schedulers["learning_rate"](indices))
                np.testing.assert_array_equal(rates, np.asarray(expected._schedulers["learning_rate"](indices)))
                self.assertEqual(actual.step.item(), trainer.step_number)
                self.assertEqual(actual.state["learning_rate"].item(), rates[trainer.step_number])
                self.assertTrue(np.isfinite(rates).all())
                self.assertTrue(np.all(rates[trainer.step_number:cut+1] == rates[trainer.step_number]))
                self.assertTrue(np.all(np.diff(rates[cut:]) < 0))
                self.assertEqual(rates[-1], 0.)
