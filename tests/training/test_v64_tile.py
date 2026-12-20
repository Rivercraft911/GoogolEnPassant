import itertools
import os
import unittest

import mlx.core as mx
import numpy as np

from benchmarks.models.v64_tile import source, tile


MODES = (("none", False), ("none", True), ("ray", False), ("query", False), ("query", True))


class TileTest(unittest.TestCase):
    def test_tile_and_lane_coverage(self):
        cells = []
        for lane in range(32):
            r = ((lane >> 1) & 3) | ((lane >> 2) & 4)
            c = ((lane & 1) << 1) | ((lane >> 1) & 4)
            cells.extend([(r, c), (r, c+1)])
        self.assertEqual(sorted(cells), list(itertools.product(range(8), repeat=2)))
        for mode in ("none", "ray", "query"):
            rows, bias = [], []
            for group in range(128):
                board = group//64
                for warp in range(8):
                    row = board*512+(group & 63)+64*warp if mode == "ray" else group*8+warp
                    rows.append(row)
                    bias.append(board*512+(row & 63)*8+((row >> 6) & 7))
            self.assertEqual(sorted(rows), list(range(1024)))
            self.assertEqual(sorted(bias), list(range(1024)))

    def test_kernel_signatures_and_invalid_combinations(self):
        seen = set()
        for (mode, value), blend in itertools.product(MODES, range(4)):
            code = source(mode, value, blend)
            for template in ("DOT", "REL", "LEFT", "RIGHT", "WRITE", "BLEND"):
                self.assertNotIn(template, code)
            self.assertEqual("keys[" in code, mode == "query")
            self.assertEqual("rays[" in code, mode == "ray")
            self.assertEqual("vals[" in code, value)
            seen.add(code)
        self.assertEqual(len(seen), 20)
        for args in [("ray", True, 2), ("none", True, 4), ("invalid", False, 0)]:
            with self.assertRaises(ValueError):
                source(*args)

    @unittest.skipUnless(os.environ.get("V64_TILE_METAL") == "1", "Requires an idle Apple GPU")
    def test_full_gpu_tile_shapes_against_reference(self):
        with mx.stream(mx.gpu):
            rng = np.random.default_rng(6411)
            def make(shape):
                return mx.array(rng.standard_normal(shape).astype(np.float32))
            q, k, v, mix = [make((2, 8, 64, 10)) for _ in range(4)]
            rays, bias = make((2, 64, 10, 64)), make((1, 8, 64, 64))
            z = q@k.swapaxes(2,3) * 10**-.5
            z = z + (bias+(mix.swapaxes(1,2)@rays).swapaxes(1,2)*10**-.5)
            expected = np.asarray(mx.softmax(z, axis=-1) @ v)
            for (mode, value), blend in itertools.product(MODES, range(4)):
                with self.subTest(mode=mode, value=value, blend=blend):
                    out = tile(q, k, v, mix, rays, bias, product=mode, value=value, blend=blend)
                    np.testing.assert_allclose(np.asarray(out), expected, atol=3e-6, rtol=5e-6)
