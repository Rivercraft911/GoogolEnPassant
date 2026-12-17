"""Train-only residual teacher over a frozen EchoBound.encode tuple."""

import mlx.core as mx
import mlx.nn as nn


class Mentor(nn.Module):
    """Score all legal proposals from board context, soft replies and competition.

    The fixed-layout board is encoded only once per position. Its output
    modulates each candidate's latent channels. Four soft pools of candidates
    give a learned reference to compare against. At initialization the policy
    equals Echo. No target or subsequent position enters the score.
    """

    def __init__(self):
        super().__init__()
        self.square = nn.Linear(96, 32, bias=False)
        self.square_norm = nn.RMSNorm(32)
        self.board = nn.Linear(2048, 1024)
        self.board2 = nn.Linear(1024, 1024)
        self.context = nn.Linear(1024, 256)
        self.move = nn.Linear(321, 128)
        self.norm = nn.RMSNorm(128)
        self.priority = nn.Linear(128, 4, bias=False)
        self.judge = nn.Linear(384, 128)
        self.delta = nn.Linear(128, 1, bias=False)
        self.delta.weight = mx.zeros_like(self.delta.weight)

    def __call__(self, z, moves, legal, logits, reply):
        b, n = logits.shape
        if n == 0:
            return logits
        rows = mx.arange(b)[:, None]
        x = self.square_norm(self.square(z))
        pos = nn.silu(self.board(x.reshape(b, 2048)))
        context = self.context(nn.silu(self.board2(pos)))[:, None, :]
        gain, bias = mx.split(context, 2, axis=-1)
        coords = mx.where(legal[..., None], moves, 0)
        a, t = x[rows, coords[..., 0]], x[rows, coords[..., 1]]
        clean = mx.where(legal[..., None, None], reply, 0.)
        reads = mx.softmax(clean.reshape(b, 2*n, 64), axis=-1) @ x
        s, d = reads[:, ::2], reads[:, 1::2]
        prior = mx.where(legal, logits, -1e9)
        relative = mx.where(legal, prior - prior.max(axis=1, keepdims=True), 0.)
        evidence = mx.concatenate((a,t,s,d,a*t,a*s,a*d,t*s,t*d,s*d,
                                   relative[..., None] * .25), axis=-1)
        h = self.norm(nn.silu(self.move(evidence) * (1. + mx.tanh(gain)) + bias))
        scores = self.priority(h) + .5 * relative[..., None]
        valid = legal[..., None]
        weights = mx.softmax(mx.where(valid, scores, -1e9), axis=1)
        mixture = mx.where(valid, weights, 0.)[..., None] * h.reshape(b,n,4,32)
        rivals = mixture.sum(axis=1).reshape(b,1,128)
        comparison = mx.concatenate((h,h-rivals,h*rivals), axis=-1)
        residual = self.delta(nn.silu(self.judge(comparison))).squeeze(-1)
        return mx.where(legal, logits + residual, -1e9)
