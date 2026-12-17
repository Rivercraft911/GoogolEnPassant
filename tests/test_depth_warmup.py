from pathlib import Path
import sys
import tempfile
import unittest

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    import depth_warmup as d
finally:
    sys.path.pop(0)


class DepthTests(unittest.TestCase):
    def test_boundaries_and_rotation(self):
        blocks = list(d.schedule(64, 96, 500000))
        self.assertEqual(len(blocks), 12)
        self.assertEqual(blocks[0], (0, ("standard", "staged")))
        self.assertEqual(blocks[1], (8, ("staged", "standard")))
        for switch, total in ((8, 24), (64, 72), (15, 56), (64, 512), (64, 96)):
            with self.assertRaises(ValueError):
                list(d.schedule(switch, total, 80000))

    def test_cold_blocks_do_not_change_warm_estimate(self):
        rows = [dict(start=i, standard=dict(seconds=100 if i in (0, 16) else 2),
                     staged=dict(seconds=1 if i < 16 else 2)) for i in range(0, 32, 8)]
        rate = d.timing(rows, 16)
        self.assertAlmostEqual(rate["projected_warm_speedup"], 4 / 3)
        self.assertEqual(rate["early"]["speedup"], 2)
        self.assertEqual(rate["full"]["speedup"], 1)

    def test_real_step_then_switch(self):
        with mx.stream(mx.cpu), tempfile.TemporaryDirectory() as tmp:
            short = d.trainer(701, short=True)
            control = d.trainer(701)
            self.assertEqual(short.model.passes, 1)
            self.assertTrue(d.same_state(short, control))
            batch = [mx.zeros((2, 64), dtype=mx.int32), mx.zeros((2, 2), dtype=mx.int32),
                     mx.array([[[1, 2], [3, 4]]] * 2), mx.ones((2, 2), dtype=mx.bool_),
                     mx.array([[1., 0.], [0., 1.]]), mx.array([.3, .7])]
            losses = d.run_steps(short, batch, mx.arange(2), 2)
            self.assertTrue(np.isfinite(losses).all())
            full = d.restart(short, 1, 701, Path(tmp) / "switch.safetensors")
            self.assertTrue(d.same_state(short, full))
            self.assertEqual(full.model.passes, 2)
            losses = d.run_steps(full, batch, mx.arange(2), 2)
            self.assertTrue(np.isfinite(losses).all())
            self.assertEqual(full.step_number, 2)
