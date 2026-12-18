import unittest

import mlx.core as mx
import numpy as np

from benchmarks.training.rev2_cuda_relative import relative, relative_cpu


def check_lookup(case, lookup):
    """Exercise a compiled forward and VJP, including noncontiguous views."""
    def step(table, cot):
        (value,), (grad,) = mx.vjp(lookup, [table], [cot])
        return value, grad

    step = mx.compile(step)
    rng = np.random.default_rng(633211)
    q, k = np.indices((64, 64))
    ids = (15 * (7 + q // 8 - k // 8) + (7 + q % 8 - k % 8)).ravel()
    for dtype, heads in ((mx.float32, 4), (mx.bfloat16, 6), (mx.float16, 4), (mx.float32, 6)):
        with case.subTest(dtype=dtype, heads=heads):
            def values(width):
                # Dyadic inputs make sums exact in FP32. Several bins will round
                # differently if the kernel accumulates in the input precision.
                x = rng.integers(-128, 128, (3, width, heads)).astype(np.float32) / 64
                return mx.array(x).astype(dtype).transpose(0, 2, 1)

            table, cot = values(225), values(4096)
            value, grad = step(table, cot)
            case.assertEqual((value.shape, value.dtype), (cot.shape, dtype))
            case.assertEqual((grad.shape, grad.dtype), (table.shape, dtype))
            x = np.asarray(table.astype(mx.float32))
            weights = np.asarray(cot.astype(mx.float32))
            expected = np.stack([weights[..., ids == r].sum(-1) for r in range(225)], axis=-1)
            rounded = mx.array(expected).astype(dtype).astype(mx.float32)
            np.testing.assert_array_equal(np.asarray(value.astype(mx.float32)), x[..., ids])
            np.testing.assert_array_equal(np.asarray(grad.astype(mx.float32)), np.asarray(rounded))


class RelativeTests(unittest.TestCase):
    def test_reference(self):
        with mx.stream(mx.cpu):
            check_lookup(self, relative_cpu)

    def test_reject_wrong_shape_and_dtype_before_launch(self):
        with mx.stream(mx.cpu):
            for lookup in (relative, relative_cpu):
                for shape in ((), (1, 224), (0, 225), (2, 4096)):
                    with self.assertRaises(ValueError):
                        lookup(mx.zeros(shape))
                with self.assertRaises(TypeError):
                    lookup(mx.zeros((1, 225), dtype=mx.int32))

    @unittest.skipUnless(mx.cuda.is_available(), "Requires MLX CUDA")
    def test_cuda(self):
        with mx.stream(mx.gpu):
            check_lookup(self, relative)
