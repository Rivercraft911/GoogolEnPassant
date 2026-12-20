"""Keep the 64-square residual while the middle blocks work on 16 regions."""

import mlx.core as mx
import mlx.nn as nn

from benchmarks.models.scale_family import ScaledEcho, Spec
from benchmarks.training.split_qkv import _block, _SplitFeatures
from gep.models.backbone import sightlines


SPEC = Spec(128, 4, 320, 4, 2)


def pack(x):
    """Group each two-by-two region in file-major order within each rank."""
    batch, squares, d = x.shape
    if squares != 64:
        raise ValueError("Expected all 64 squares")
    return x.reshape(batch, 4, 2, 4, 2, d).transpose(0, 1, 3, 2, 4, 5).reshape(batch, 16, 4*d)


def unpack(x):
    batch, regions, width = x.shape
    if regions != 16 or width % 4:
        raise ValueError("Expected four square vectors per region")
    return x.reshape(batch, 4, 4, 2, 2, width//4).transpose(0, 1, 3, 2, 4, 5).reshape(batch, 64, width//4)


class Hourglass(_SplitFeatures, ScaledEcho):
    """Read and update each square separately before and after the smaller stack."""

    def __init__(self, repeats=1):
        if type(repeats) is not int or repeats not in (1, 2):
            raise ValueError("Expected one or two middle traversals")
        super().__init__(SPEC)
        self.repeats = repeats
        # The two transition matrices belong to the BF16/Muon part of the network.
        first, last = self.blocks[1:3]
        first.gab = last.gab = None
        first.input_norm = nn.RMSNorm(SPEC.dim, eps=2**-23)
        first.compress = nn.Linear(4*SPEC.dim, SPEC.dim, bias=False)
        last.expand = nn.Linear(SPEC.dim, 4*SPEC.dim, bias=False)
        last.expand.weight = mx.zeros_like(last.expand.weight)

    def middle(self, x):
        first, last = self.blocks[1:3]
        reduced = first.compress(pack(first.input_norm(x)))
        for _ in range(self.repeats):
            reduced = _block(first, reduced, None)
            reduced = _block(last, reduced, None)
        return x + unpack(last.expand(reduced))

    def features(self, boards, aux):
        x = self.piece(boards) + self.square
        x = x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None]
        x = x.astype(self.blocks[0].qkv.weight.dtype)
        masks = sightlines(boards).astype(x.dtype)

        def bias(mix):
            return self._relative(self.templates(mix[..., :16])) + mix[..., 16:] @ masks

        for _ in range(self.passes):
            x = _block(self.blocks[0], x, bias)
            x = self.middle(x)
            x = _block(self.blocks[3], x, bias)
        return self.norm(x.astype(self.pq.weight.dtype))


def build(repeats, *, metal=False):
    if metal:
        from benchmarks.training.metal_backbone import relative

        class MetalHourglass(Hourglass):
            _relative = staticmethod(relative)

        return MetalHourglass(repeats)
    return Hourglass(repeats)
