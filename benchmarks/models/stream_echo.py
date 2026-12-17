"""Two residual streams inspired by https://arxiv.org/abs/2512.24880.

This experiment uses fixed per-layer coefficients learned across boards.
It omits the dynamic mixing and matrix projection in mHC.
"""
import math

import mlx.core as mx

from gep.models.backbone import REL, sightlines
from gep.models.echo import EchoModel


class StreamEcho(EchoModel):
    """Keep a signed trace of seven previous residual updates.

    Read coefficients are zero initially. The first read has no past, the
    last layer has no later reader, and the first update has no old trace.
    """

    def __init__(self):
        super().__init__()
        self.read_mix = mx.zeros(7)
        self.keep_mix = mx.full((6,), math.atanh(0.75))
        self.write_mix = mx.array([(-1)**i * math.atanh(0.5) for i in range(7)])

    def features(self, boards, aux):
        mean = self.piece(boards) + self.square
        mean = mean + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None]
        mean = mean.astype(self.blocks[0].qkv.weight.dtype)
        masks = sightlines(boards).astype(mean.dtype)

        def bias(mix):
            learned = self.templates(mix[..., :16])
            return mx.take(learned, REL, axis=-1) + mix[..., 16:] @ masks

        read, keep, write = (mx.tanh(p).astype(mean.dtype)
                             for p in (self.read_mix, self.keep_mix, self.write_mix))
        trace = 0
        for i in range(8):
            shift = read[i - 1] * trace if i else 0
            x = mean + shift
            out = self.blocks[i % 4](x, bias)
            # The main stream accumulates the block update without the read.
            mean = out - shift
            if i < 7:
                delta = write[i] * (out - x)
                trace = delta + keep[i - 1] * trace if i else delta
        return self.norm(mean.astype(self.pq.weight.dtype))
