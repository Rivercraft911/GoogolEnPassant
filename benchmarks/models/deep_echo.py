"""V37 deep, narrow Echo with an optional bounded memory of residual updates.

Retains the GEP two-read scorer. Depth and query-conditioned relative bias are
inspired by KilroyHere/chess-nn. The second stream adapts GEP's StreamEcho.
"""
from dataclasses import dataclass
import math

import mlx.core as mx
import mlx.nn as nn

from benchmarks.models.scale_family import ScaledEcho, Spec
from gep.models.backbone import REL, sightlines


@dataclass(frozen=True)
class Plan:
    spec: Spec
    trace: bool


DEEP = Spec(56, 4, 104, 14, 1)
SHARED = Spec(80, 8, 140, 7, 2)
THIN = Spec(56, 4, 104, 7, 2)
PLANS = {"deep56": Plan(DEEP, False), "deep56_trace": Plan(DEEP, True),
         "shared80": Plan(SHARED, False), "shared80_trace": Plan(SHARED, True),
         "shared56": Plan(THIN, False)}


class DeepEcho(ScaledEcho):
    """Share spatial offset weights. Let each square score four line types."""

    def __init__(self, plan):
        spec = plan.spec
        super().__init__(spec)
        self.cfg.gab = False
        self.templates = None
        self.offset = mx.zeros((spec.heads, 225))
        for b in self.blocks:
            b.gab = None
            b.ray_keys = 0.02 * mx.random.normal((b.h, spec.dim // b.h, 4))
        self.depth = spec.depth
        self.trace = plan.trace
        if self.trace:
            # An initial zero read leaves the main path unchanged.
            self.read = mx.zeros(self.depth - 1)
            self.write = mx.array([math.atanh(0.5 * (-1)**i) for i in range(self.depth - 1)])
            self.keep = mx.full((self.depth - 2,), math.log(3.0))

    @staticmethod
    def advance(b, x, offsets, rays):
        n, t, d = x.shape
        kdim = d // b.h
        qkv = b.qkv(b.n1(x)).reshape(n, t, 3, b.h, kdim)
        q, k, v = (p.squeeze(2).transpose(0, 2, 1, 3) for p in mx.split(qkv, 3, axis=2))
        q, k = b.qn(q), b.kn(k)
        # Bias at (source, target) is a displacement prior plus the query's
        # affinity with any of four visibility relations at that square pair.
        rel = (q @ b.ray_keys).transpose(0, 2, 1, 3)
        scale = kdim**-0.5
        bias = offsets + (rel @ rays).transpose(0, 2, 1, 3) * scale
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=bias)
        x = x + b.proj(a.transpose(0, 2, 1, 3).reshape(n, t, d))
        g, u = mx.split(b.up(b.n2(x)), 2, axis=-1)
        return x + b.down(nn.silu(g) * u)

    def features(self, boards, aux):
        state = self.piece(boards) + self.square
        state = state + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None]
        state = state.astype(self.blocks[0].qkv.weight.dtype)
        offsets = mx.take(self.offset, REL, axis=1).reshape(1, self.cfg.heads, 64, 64)
        offsets = offsets.astype(state.dtype)
        rays = sightlines(boards).astype(state.dtype)
        rays = rays.reshape(len(boards), 4, 64, 64).transpose(0, 2, 1, 3)
        if self.trace:
            read = mx.tanh(self.read).astype(state.dtype)
            write = mx.tanh(self.write).astype(state.dtype)
            keep = mx.sigmoid(self.keep).astype(state.dtype)
        for i in range(self.depth):
            b = self.blocks[i % len(self.blocks)]
            shift = read[i - 1] * memory if self.trace and i else 0
            x = state + shift
            out = self.advance(b, x, offsets, rays)
            state = out - shift
            if self.trace and i < self.depth - 1:
                delta = write[i] * (out - x)
                if i:
                    k = keep[i - 1]
                    memory = k * memory + (1 - k) * delta
                else:
                    memory = delta
        return self.norm(state.astype(self.pq.weight.dtype))


def build(name):
    if name == "echo":
        from gep.models.echo import EchoModel
        return EchoModel()
    return DeepEcho(PLANS[name])
