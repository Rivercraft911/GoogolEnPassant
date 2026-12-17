"""A recurrent candidate comparison for frozen EchoBound.encode tuples."""

import mlx.core as mx
import mlx.nn as nn


class Eight(nn.Module):
    """Let up to eight legal proposals compete using their latent replies.

    Return full-width logits. The original favorite anchors the correction to
    zero, keeping moves below the shortlist from entering by a uniform drop.
    rounds=0 scores each proposal from its own initial evidence. Higher counts
    reuse the same challenger weighting and gated update each round.
    """

    def __init__(self):
        super().__init__()
        self.project = nn.Linear(96, 8, bias=False)
        self.square_norm = nn.RMSNorm(8)
        self.seed = nn.Linear(48, 12)
        self.state_norm = nn.RMSNorm(12)
        self.query = nn.Linear(12, 12, bias=False)
        self.update_state = nn.Linear(24, 12)
        self.gate = nn.Linear(12, 1)
        self.delta = nn.Linear(12, 1, bias=False)
        self.delta.weight = mx.zeros_like(self.delta.weight)

    def _initialize(self, z, moves, valid, reply):
        squares = self.square_norm(self.project(z))
        rows = mx.arange(z.shape[0])[:, None]
        ids = mx.where(valid[:, :, None], moves, 0)
        origin = squares[rows, ids[..., 0]]
        end = squares[rows, ids[..., 1]]
        clean = mx.where(valid[:, :, None, None], reply, 0.)
        weights = mx.softmax(clean, axis=-1)
        # Two soft endpoint estimates from Echo's candidate-specific maps.
        evidence = weights.reshape(z.shape[0], -1, 64) @ squares
        source, target = evidence[:, ::2], evidence[:, 1::2]
        state = mx.concatenate([origin, end, source, target,
                                (end - origin) * (target - source), end * target], axis=-1)
        return nn.silu(self.seed(state))

    def _round(self, state, prior, valid):
        k = state.shape[1]
        h = self.state_norm(state)
        # Prior is each rival's frozen score, revised by the current readout.
        priority = prior + self.delta(h).squeeze(-1)
        pair = self.query(h) @ h.transpose(0, 2, 1) * (12 ** -.5)
        visible = valid[:, None, :] & ~mx.eye(k, dtype=mx.bool_)[None]
        weights = mx.softmax(mx.where(visible, pair + priority[:, None, :], -1e9), axis=-1)
        rival = mx.where(visible, weights, 0.) @ h
        contrast = mx.concatenate([h - rival, h * rival], axis=-1)
        step = mx.sigmoid(self.gate(h)) * mx.tanh(self.update_state(contrast))
        return state + mx.where(valid[:, :, None], step, 0.)

    def __call__(self, z, moves, legal, logits, reply, rounds=2):
        if not isinstance(rounds, int) or rounds < 0:
            raise ValueError("Expected a nonnegative integer round count")
        b, n = logits.shape
        if (z.shape != (b, 64, 96) or moves.shape != (b, n, 2)
                or legal.shape != (b, n) or reply.shape != (b, n, 2, 64)):
            raise ValueError("Expected a matching EchoBound.encode tuple")
        if n == 0:
            return logits
        idx = mx.argsort(mx.where(legal, -logits, float('inf')), axis=1)[:, :min(8, n)]
        idx = idx.astype(mx.int32)
        rows = mx.arange(b)[:, None]
        valid = legal[rows, idx]
        prior = mx.where(valid, logits[rows, idx], 0.)
        state = self._initialize(z, moves[rows, idx], valid, reply[rows, idx])
        for _ in range(rounds):
            state = self._round(state, prior, valid)
        delta = self.delta(self.state_norm(state)).squeeze(-1)
        shift = mx.where(valid, delta - delta[:, :1], 0.)
        change = mx.put_along_axis(mx.zeros_like(logits), idx, shift, axis=1)
        return mx.where(legal, logits + change, -1e9)
