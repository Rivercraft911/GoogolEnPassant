from unittest import TestCase

import chess
import mlx.core as mx
import mlx.nn as nn
import numpy as np

from benchmarks.models import v64_hourglass as hg
from gep.board import encode_boards
from gep.models.backbone import count_params
from gep.training.scale_core import compute_weights


class HourglassTests(TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(6411)

    def test_square_order(self):
        x = mx.arange(2*64*3).reshape(2, 64, 3)
        packed = hg.pack(x)
        self.assertEqual(packed.shape, (2, 16, 12))
        for i in range(16):
            a = (i//4)*16+2*(i%4)
            np.testing.assert_array_equal(np.array(packed[:, i]).reshape(2, 4, 3),
                                          np.array(x)[:, [a, a+1, a+8, a+9]])
        np.testing.assert_array_equal(hg.unpack(packed), x)
        with self.assertRaises(ValueError):
            hg.pack(x[:, :32])
        with self.assertRaises(ValueError):
            hg.unpack(packed[:, :, :11])

    def test_square_path_and_gradients(self):
        model = hg.build(1)
        self.assertEqual(count_params(model), 976390)
        x = mx.random.normal((2, 64, 128))
        np.testing.assert_array_equal(model.middle(x), x)
        cast = compute_weights(model.parameters(), "bf16")
        self.assertEqual(cast["blocks"][1]["compress"]["weight"].dtype, mx.bfloat16)
        self.assertEqual(cast["blocks"][2]["expand"]["weight"].dtype, mx.bfloat16)
        self.assertEqual(cast["query"]["weight"].dtype, mx.float32)
        def energy(net):
            return mx.mean(net.middle(x)**2)
        _, grad = nn.value_and_grad(model, energy)(model)
        self.assertGreater(float(mx.abs(grad["blocks"][2]["expand"]["weight"]).sum()), 0)
        # The next update can reach the inner attention and both transition matrices.
        model.blocks[2].expand.weight = .015*mx.random.normal((512, 128))
        _, grad = nn.value_and_grad(model, energy)(model)
        for i, attr in ((1, "compress"), (1, "proj"), (2, "proj"), (2, "expand")):
            slope = np.asarray(grad["blocks"][i][attr]["weight"])
            self.assertTrue(np.isfinite(slope).all())
            self.assertGreater(np.abs(slope).sum(), 0)

    def test_move_interface_and_reuse(self):
        with self.assertRaises(ValueError):
            hg.build(3)
        model = hg.build(2)
        self.assertEqual(count_params(model), 976390)
        x, aux, _ = encode_boards([chess.Board()])
        data = [mx.array(x), mx.array(aux), mx.array([[[12, 28], [6, 21], [0, 0]]]),
                mx.array([[True, True, False]])]
        model.blocks[1].proj.weight = .1*mx.eye(128)
        model.blocks[2].expand.weight = .015*mx.random.normal((512, 128))
        out, value, reply = model(*data)
        self.assertEqual(out.shape, (1, 3))
        self.assertLess(float(out[0, -1]), -1e8)
        for t in (out, value, reply):
            self.assertTrue(np.isfinite(np.asarray(t)).all())
        model.repeats = 1
        self.assertFalse(np.array_equal(np.asarray(out), np.asarray(model(*data)[0])))
