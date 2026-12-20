from unittest import TestCase

import mlx.core as mx

from benchmarks.models.rev2 import build
from benchmarks.training import rev2, v64_shapes as shapes


class ShapeTest(TestCase):
    def test_sizes_depth_and_reference(self):
        with mx.stream(mx.cpu):
            for name, spec in shapes.SHAPES.items():
                state = shapes.trainer(name)
                self.assertEqual(state.model.passes*len(state.model.blocks), spec.depth)
                self.assertEqual(state.model.cfg.dim, spec.dim)
                self.assertEqual(state.model.cfg.heads, spec.heads)
                self.assertTrue(950_000 <= state.size < 1_000_000)
                mx.random.seed(6411)
                plain = shapes.construct(name, metal=False)
                self.assertEqual(rev2.fingerprint(state.params["weights"]), rev2.fingerprint(plain.parameters()))
                if name == "reference":
                    mx.random.seed(6411)
                    self.assertEqual(rev2.fingerprint(state.params["weights"]),
                                     rev2.fingerprint(build("book", "echo").parameters()))

    def test_all_rounds_depth_and_median(self):
        rates = {k: dict(paired_ratios=[1.]*3) for k in shapes.SHAPES}
        self.assertEqual(shapes.candidates(rates), [])
        rates["128x4"]["paired_ratios"] = [1.22, 1.19, 1.2]
        rates["128x8"]["paired_ratios"] = [1.11, 1.11, 2.]
        rates["192x3"]["paired_ratios"] = [2.] * 3
        rates["144x3"]["paired_ratios"] = [1.21, 1.22, 1.09]
        self.assertEqual(shapes.candidates(rates), ["128x4", "128x8"])
        for data in ([1.2, 1.2], [float("nan"), 2., 2.]):
            rates["128x4"]["paired_ratios"] = data
            with self.assertRaises(ValueError):
                shapes.candidates(rates)
        del rates["128x4"]
        with self.assertRaises(ValueError):
            shapes.candidates(rates)
