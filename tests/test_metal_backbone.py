from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np

from gep.echo_workspace import EchoWorkspace
from gep.model import REL
from gep.scale_core import Trainer, ARCH

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    from metal_backbone import NAME, MetalTrainer, MetalWorkspace, relative
finally:
    sys.path.pop(0)


class MetalTests(unittest.TestCase):
    def test_packed_readout(self):
        with mx.stream(mx.cpu):
            mx.random.seed(9)
            base, other = EchoWorkspace(), MetalWorkspace()
            other.update(base.parameters())
            inputs = (mx.arange(128).reshape(2, 64) % 13, mx.array([[1, 0], [2, 1]]),
                      mx.array([[[1, 3], [2, 8]], [[9, 3], [-1, 255]]]),
                      mx.array([[True, True], [True, False]]))
            for args in [(True, True), (False, True), (True, False)]:
                for a, b in zip(base(*inputs, *args), other(*inputs, *args), strict=True):
                    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=2e-6, rtol=1e-5)

    def test_grouping_keeps_the_optimizer_layout(self):
        with mx.stream(mx.cpu), patch.dict(ARCH, {NAME: MetalWorkspace}):
            opt = Trainer("echo-workspace", 77, 32).opt
            grouped = MetalTrainer(NAME, 77, 32).opt
            shapes = lambda state: {k: (v.shape, v.dtype) for k, v in tree_flatten(state)}
            self.assertEqual(shapes(opt.state), shapes(grouped.state))

    @unittest.skipUnless(mx.default_device() == mx.gpu, "Metal GPU check")
    def test_relative_backward(self):
        rng = np.random.default_rng(3779)
        ids = np.asarray(REL)
        for dtype in (mx.float32, mx.bfloat16):
            coeff = mx.array(rng.normal(size=(5, 4, 225))).astype(dtype)
            weights = mx.array(rng.normal(size=(5, 4, 4096))).astype(dtype)
            gradient = mx.compile(mx.grad(lambda c: (relative(c) * weights).sum()))(coeff)
            w = np.asarray(weights.astype(mx.float32)).astype(np.float64)
            sums = np.stack([w[:, :, ids == i].sum(-1) for i in range(225)], axis=-1)
            reference = mx.array(sums).astype(dtype).astype(mx.float32)
            np.testing.assert_allclose(np.asarray(gradient.astype(mx.float32)), np.asarray(reference),
                                       rtol=0, atol=1e-4)
