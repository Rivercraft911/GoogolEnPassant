"""GoogolEnPassant backbone. Adapted from Pawn and TinyPawn (see licenses/)."""
from dataclasses import dataclass

import chess
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from ..board import N_CASTLE, N_EP, N_PIECE


@dataclass
class Config:
    dim: int = 96
    layers: int = 8
    heads: int = 4
    mlp_mult: float = 2.0
    gab: bool = True
    gab_pool: int = 4  # channels per square after average pooling
    gab_hidden: int = 32
    gab_templates: int = 16
    policy_dim: int = 32
    value_dim: int = 8


class GAB(nn.Module):
    """Board-conditioned attention bias: per-layer mixing weights over a shared template bank."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.compress = nn.Linear(64 * cfg.gab_pool, cfg.gab_hidden)
        self.norm1 = nn.LayerNorm(cfg.gab_hidden)
        self.mix = nn.Linear(cfg.gab_hidden, cfg.heads * cfg.gab_templates)
        self.norm2 = nn.LayerNorm(cfg.gab_templates)

    def __call__(self, x, templates):
        B = x.shape[0]
        c = self.cfg
        z = x.reshape(B, 64, c.gab_pool, -1).mean(-1).reshape(B, -1)
        z = self.norm1(nn.gelu(self.compress(z)))
        z = self.norm2(nn.gelu(self.mix(z)).reshape(B, c.heads, c.gab_templates))
        return templates(z).reshape(B, c.heads, 64, 64).astype(x.dtype)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d, h = cfg.dim, cfg.heads
        self.h = h
        self.n1 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qn = nn.RMSNorm(d // h)
        self.kn = nn.RMSNorm(d // h)
        self.proj = nn.Linear(d, d, bias=False)
        self.gab = GAB(cfg) if cfg.gab else None
        self.n2 = nn.RMSNorm(d)
        hid = int(cfg.mlp_mult * d)
        self.up = nn.Linear(d, 2 * hid, bias=False)
        self.down = nn.Linear(hid, d, bias=False)
        self.proj.weight = mx.zeros_like(self.proj.weight)
        self.down.weight = mx.zeros_like(self.down.weight)

    def __call__(self, x, templates):
        B, T, D = x.shape
        y = self.n1(x)
        qkv = self.qkv(y).reshape(B, T, 3, self.h, D // self.h).transpose(2, 0, 3, 1, 4)
        q, k, v = self.qn(qkv[0]), self.kn(qkv[1]), qkv[2]
        bias = self.gab(y, templates) if self.gab is not None else None
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=(D // self.h) ** -0.5, mask=bias)
        x = x + self.proj(a.transpose(0, 2, 1, 3).reshape(B, T, D))
        g, u = mx.split(self.up(self.n2(x)), 2, axis=-1)
        return x + self.down(nn.silu(g) * u)


class Pawn(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.piece = nn.Embedding(N_PIECE, d)
        self.square = mx.random.normal((64, d)) * 0.02
        self.castle = nn.Embedding(N_CASTLE, d)
        self.ep = nn.Embedding(N_EP, d)
        if cfg.gab:
            self.templates = nn.Linear(cfg.gab_templates, 64 * 64)
            self.templates.weight = mx.random.normal(self.templates.weight.shape) * 0.02
            self.templates.bias = mx.zeros_like(self.templates.bias)
        else:
            self.templates = None
        self.blocks = [Block(cfg) for _ in range(cfg.layers)]
        self.norm = nn.RMSNorm(d)
        self.pq = nn.Linear(d, cfg.policy_dim)
        self.pk = nn.Linear(d, cfg.policy_dim)
        self.v1 = nn.Linear(d, cfg.value_dim)
        self.v2 = nn.Linear(64 * cfg.value_dim, 64)
        self.v3 = nn.Linear(64, 1)


def count_params(m: nn.Module) -> int:
    return sum(v.size for _, v in tree_flatten(m.parameters()))


def geometry():
    # Count pieces strictly between endpoints by multiplying occupancy by this matrix.
    between = np.zeros((64,4096), dtype=np.float32)
    for i in range(64):
        for j in range(64):
            for k in chess.scan_forward(chess.between(i,j)):
                between[k,64*i+j] = 1
    y,x = np.divmod(np.arange(64),8)
    dy = y[:,None] - y[None,:]
    dx = x[:,None] - x[None,:]
    rel = (dy+7)*15 + (dx+7)
    straight = (dy==0) ^ (dx==0)
    diag = (abs(dy)==abs(dx)) & (dy!=0)
    return (mx.array(between), mx.array(rel.flatten().astype(np.int32)),
            mx.array(np.stack([straight,diag]).reshape(2,4096)))


BETWEEN, REL, RAYS = geometry()


def sightlines(squares):
    n = ((squares != 0).astype(mx.float32) @ BETWEEN)[:,None,:]
    return mx.concatenate([RAYS & (n==0), RAYS & (n==1)], axis=1).astype(mx.float32)


class David(Pawn):
    def __init__(self):
        # 16 learned relative templates and 4 position-specific visibility maps.
        super().__init__(Config(gab_templates=20))
        self.templates = nn.Linear(16,225)
        for b in self.blocks:
            for layer in (b.n1,b.n2,b.qn,b.kn):
                layer.eps = 2**-23
        self.norm.eps = 2**-23

    def features(self, boards, aux):
        x = self.piece(boards) + self.square
        x = x + (self.castle(aux[:,0]) + self.ep(aux[:,1]))[:,None]
        x = x.astype(self.blocks[0].qkv.weight.dtype)
        masks = sightlines(boards).astype(x.dtype)
        def bias(mix):
            learned = self.templates(mix[...,:16])
            return mx.take(learned, REL, axis=-1) + mix[...,16:] @ masks
        for _ in range(getattr(self, "passes", 1)):
            for block in self.blocks:
                x = block(x, bias)
        return self.norm(x.astype(self.pq.weight.dtype))


class ReplyModel(David):
    """Score every candidate in parallel. No successor positions or engine calls."""
    def __init__(self):
        super().__init__()
        # Each candidate asks two questions. Where does the reply start and end?
        self.query = nn.Linear(192, 64)
        self.key = nn.Linear(96, 64)
        self.content = nn.Linear(96, 32)
        self.judge = nn.Linear(128, 32)
        self.delta = nn.Linear(32, 1)
        self.delta.weight = mx.zeros_like(self.delta.weight)
        self.delta.bias = mx.zeros_like(self.delta.bias)

    def __call__(self, pieces, aux, moves, legal, refine=True):
        x = self.features(pieces, aux)                    # [batch,64,96]
        b, n, _ = moves.shape
        batch = mx.arange(b)[:,None]
        start, end = x[batch,moves[:,:,0]], x[batch,moves[:,:,1]]
        direct = (self.pq(start)*self.pk(end)).sum(-1) / (32**0.5)
        value = self.v3(nn.gelu(self.v2(nn.gelu(self.v1(x)).reshape(b,-1)))).squeeze(-1)
        q = self.query(mx.concatenate([start,end], axis=-1)).reshape(b,n,2,32)
        k = self.key(x).reshape(b,64,2,32)
        reply = (q.transpose(0,2,1,3) @ k.transpose(0,2,3,1)) / (32**0.5)
        reply = reply.transpose(0,2,1,3)                # [batch,moves,2,64]
        if refine:
            # The model gets a soft summary of the two squares. No discrete reply is played.
            weights = mx.softmax(reply, axis=-1).reshape(b,n*2,64)
            summary = (weights @ self.content(x)).reshape(b,n,64)
            evidence = mx.concatenate([q.reshape(b,n,64),summary],axis=-1)
            direct = direct + self.delta(nn.silu(self.judge(evidence))).squeeze(-1)
        return mx.where(legal,direct,-1e9), value, reply


# Static source -> target geometry. No successor boards or reply list.
_y, _x = np.divmod(np.arange(64), 8)
_dy = _y[None, :] - _y[:, None]
_dx = abs(_x[None, :] - _x[:, None])
_dist = np.maximum(abs(_dy), _dx)
_KING = mx.array(_dist == 1)
_KNIGHT = mx.array(_dx * abs(_dy) == 2)
_UP = mx.array((_dx == 1) & (_dy == 1))
_DOWN = mx.array((_dx == 1) & (_dy == -1))
_EYE = mx.eye(13)
_SQ = mx.arange(64)
_ORTH, _DIAG = (a.reshape(64,64) for a in RAYS)


def _pressure(p, free, source):
    """Static control patterns, including defended occupied squares."""
    pawn = mx.where(p == 1, _UP[source], (p == 7) & _DOWN[source])
    return (pawn | (((p == 2) | (p == 8)) & _KNIGHT[source])
            | (((p == 6) | (p == 12)) & _KING[source])
            | (free & ((_ORTH[source] & ((p == 4) | (p == 10) | (p == 5) | (p == 11)))
                     | (_DIAG[source] & ((p == 3) | (p == 9) | (p == 5) | (p == 11))))))


def _zone(king, blockers, batch):
    counts = blockers[batch[:,0], king]
    return mx.stack([_KING[king], _KNIGHT[king], _UP[king], _DOWN[king],
                     _ORTH[king] & (counts == 0), _DIAG[king] & (counts == 0),
                     _ORTH[king] & (counts == 1), _DIAG[king] & (counts == 1)], -1)
