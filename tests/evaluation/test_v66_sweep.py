import unittest
from unittest.mock import patch

import numpy as np

try:
    import mlx.core as mx
except ImportError:
    mx = None


@unittest.skipIf(mx is None, "MLX is required for Book")
class Sweep(unittest.TestCase):
    def test_independent_calls(self):
        from benchmarks.evaluation.v66_sweep import time_and_verify, traversal
        from benchmarks.models.rev2 import build
        with mx.stream(mx.cpu):
            net = build("book", "echo")
            batch = (mx.zeros((2, 64), mx.int32), mx.zeros((2, 2), mx.int32),
                     mx.array([[[2, 3], [2, 4]], [[5, 6], [0, 0]]]),
                     mx.array([[True, True], [True, False]]))
            depths = (1, 2, 3, 5)
            timing = time_and_verify(net, batch, lambda: None, depths)
            self.assertEqual(len(timing), 4)
            self.assertEqual(net.passes, 2)
            pred, _, v, delta, valid = traversal(net, *batch, depths)
            self.assertEqual(delta.shape, (4, 2, 3))
            self.assertEqual(v.shape, (4, 2))
            self.assertTrue(valid.item())
            self.assertEqual(np.asarray(pred[:, 1]).tolist(), [0]*4)
            self.assertTrue((np.asarray(delta[0, :, :2]) == 0).all())
            with self.assertRaises(ValueError):
                traversal(net, *batch, (3, 2))
            with patch("numpy.testing.assert_allclose", side_effect=RuntimeError("fail")):
                with self.assertRaises(RuntimeError):
                    time_and_verify(net, batch, lambda: None, depths)
            self.assertEqual(net.passes, 2)

    def test_rank_and_turnover(self):
        from benchmarks.evaluation.v66_sweep import longer, transitions
        rows = [dict(depth=d, hits=h, solved=s) for d, h, s in
                [(4, 9, 9), (5, 8, 1), (6, 8, 7), (7, 2, 7)]]
        self.assertEqual(longer(rows), 6)
        self.assertEqual(longer(rows[::2] + [dict(depth=8, hits=8, solved=7)]), 6)
        a = np.array([False, False, True, True, True])
        b = np.array([True, False, False, False, True])
        self.assertEqual(transitions(a, b), dict(gained=1, lost=2, net=-1))
