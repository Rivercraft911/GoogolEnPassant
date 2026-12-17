"""Six board-block calls with the input and output blocks used only once."""

import mlx.core as mx

from gep.models.backbone import REL, sightlines
from gep.models.echo import EchoModel


class HingeEcho(EchoModel):
    """Learn how much of a second look through the middle two blocks to keep.

    The gate starts at zero, so all predictions match a one-pass Echo at
    initialization. Every position still pays for six block calls.
    """

    def __init__(self):
        super().__init__()
        self.passes = 1
        self.revisit = mx.zeros((self.cfg.dim,))

    def features(self, boards, aux):
        x = self.piece(boards) + self.square
        x = x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None]
        x = x.astype(self.blocks[0].qkv.weight.dtype)
        masks = sightlines(boards).astype(x.dtype)

        def bias(mix):
            learned = self.templates(mix[..., :16])
            return mx.take(learned, REL, axis=-1) + mix[..., 16:] @ masks

        first, b, c, last = self.blocks
        x = first(x, bias)
        x = c(b(x, bias), bias)
        correction = c(b(x, bias), bias) - x
        # Bound each channel's correction. Negative gates can undo an update.
        gate = mx.tanh(self.revisit).astype(x.dtype)
        x = last(x + gate * correction, bias)
        return self.norm(x.astype(self.pq.weight.dtype))
