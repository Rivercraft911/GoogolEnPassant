from pathlib import Path
import sys
import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from gep.deliberate import DeliberateModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    from latent_probe import FutureProbe, loss, targets
finally:
    sys.path.pop(0)


def synthetic(n):
    return (mx.random.randint(0, 13, (n, 64)), mx.zeros((n, 2), mx.int32),
            mx.random.randint(0, 64, (n, 4, 2)), mx.ones((n, 4), mx.bool_))


class FutureTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(19)
        self.teacher = DeliberateModel()
        self.roots, self.children = synthetic(2), synthetic(4)
        self.pair = mx.array([[0, 2], [1, 3]])

    def test_swap_and_freeze(self):
        old, delta = targets(self.teacher, self.roots, self.children, self.pair)
        student = DeliberateModel()
        student.update(self.teacher.parameters())
        probe = FutureProbe(student)
        call = nn.value_and_grad(probe, loss)
        value, grads = call(probe, self.roots, self.pair, old, delta)
        swapped = tuple(t[mx.array([1, 0, 3, 2])] for t in self.children)
        reverse = self.pair[:, ::-1]
        old2, delta2 = targets(self.teacher, self.roots, swapped, reverse)
        np.testing.assert_allclose(delta2, -delta, atol=1e-6)
        np.testing.assert_allclose(value, loss(probe, self.roots, reverse, old2, delta2))
        self.assertAlmostEqual(loss(probe, self.roots, self.pair, old, delta, weight=0).item(), 0)
        self.assertTrue(all(k.startswith("workspace.") for k, _ in tree_flatten(grads["student"])))
        for branch in (grads["student"]["workspace"], grads["decoder"]):
            self.assertGreater(sum(mx.abs(g).sum().item() for _, g in tree_flatten(branch)), 0)

    def test_invalid_pair_or_empty_child(self):
        with self.assertRaises(ValueError):
            targets(self.teacher, self.roots, self.children, mx.zeros((2, 2), mx.int32))
        empty = (*self.children[:3], mx.zeros_like(self.children[3]))
        with self.assertRaises(ValueError):
            targets(self.teacher, self.roots, empty, self.pair)
