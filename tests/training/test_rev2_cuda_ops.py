"""Numerical checks for alternate kernels. No paid resources required."""

import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from benchmarks.models.rev2 import SPRINT, build
from benchmarks.training.rev2 import fingerprint
from benchmarks.training.rev2_cuda_ops import ExpandedTemplates, implementation
from benchmarks.training.split_qkv import _SplitFeatures
from gep.models.backbone import REL


class TemplateTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))

    def test_expansion_preserves_the_linear_map_and_its_adjoint(self):
        mx.random.seed(75)
        lin = nn.Linear(16, 225)
        vector = mx.random.normal((2, 4, 16))
        upstream = mx.random.normal((2, 4, 4096))

        def project(w, b, x, expanded):
            if expanded:
                layer = ExpandedTemplates(lin)
                layer.weight, layer.bias = w, b
                return layer(x)
            return mx.take(mx.addmm(b, x, w.T), REL, axis=-1)

        def grads(expanded):
            return mx.vjp(lambda w, b, x: project(w, b, x, expanded),
                          [lin.weight, lin.bias, vector], [upstream])

        normal, standard = grads(False)
        alternate, actual = grads(True)
        np.testing.assert_allclose(normal[0], alternate[0], atol=1e-6)
        for a, b in zip(standard, actual, strict=True):
            np.testing.assert_allclose(a, b, atol=.0004, rtol=2e-5)

    def test_no_parameter_or_readout_change(self):
        boards = mx.arange(128).reshape(2, 64) % 12
        aux = mx.zeros((2, 2), dtype=mx.int32)
        moves = mx.arange(20).reshape(2, 5, 2)
        mask = mx.ones((2, 5), dtype=mx.bool_)
        for variant in SPRINT:
            mx.random.seed(123)
            ref = build("blunder", variant)
            for block in ref.blocks:
                block.proj.weight = mx.random.normal(block.proj.weight.shape) * .03
            with implementation("expanded"):
                new = build("blunder", variant)
                new.update(ref.parameters())
                self.assertEqual(fingerprint(ref.parameters()), fingerprint(new.parameters()))
                pred = new(boards, aux, moves, mask)
                mx.eval(pred)
            truth = ref(boards, aux, moves, mask)
            for a, b in zip(truth, pred, strict=True):
                np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-4)

    def test_scope_restored_on_failure(self):
        method = _SplitFeatures._relative
        with self.assertRaisesRegex(RuntimeError, "stop"), implementation("expanded"):
            raise RuntimeError("stop")
        self.assertIs(method, _SplitFeatures._relative)
        with self.assertRaises(ValueError), implementation("unknown"):
            pass
