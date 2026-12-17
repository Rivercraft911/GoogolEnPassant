"""A zero-initialized trace must preserve Echo and still be learnable."""

import unittest

import chess
import mlx.core as mx
import mlx.nn as nn
import numpy as np

from benchmarks.models.stream_echo import StreamEcho
from gep.board import encode_fen
from gep.models.backbone import count_params
from gep.models.echo import EchoModel


class StreamTests(unittest.TestCase):
    def test_trace(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(2601)
        parent = EchoModel()
        for block in parent.blocks:
            block.proj.weight = mx.random.normal(block.proj.weight.shape) * .03
        child = StreamEcho()
        child.update(parent.parameters())
        self.assertEqual(count_params(child), 469162)
        pieces, castle, ep, _ = encode_fen(chess.STARTING_FEN)
        args = (mx.array(pieces[None], mx.int32), mx.array([[castle, ep]]),
                mx.array([[[12, 28], [6, 21]]]), mx.array([[True, True]]))
        for got, expected in zip(child(*args), parent(*args), strict=True):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))
        grad = nn.value_and_grad(child, lambda net: net(*args)[0][0, 0])
        _, g = grad(child)
        self.assertTrue((mx.abs(g["read_mix"]) > 0).all().item())
        child.read_mix = mx.ones_like(child.read_mix) * .1
        _, g = grad(child)
        for name in ("read_mix", "keep_mix", "write_mix"):
            self.assertTrue(mx.isfinite(g[name]).all().item())
            self.assertTrue((mx.abs(g[name]) > 0).all().item())
