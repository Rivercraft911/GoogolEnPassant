"""Score moves with two shared board summaries and a move-specific correction."""

import mlx.core as mx
import mlx.nn as nn

from .compact_reply import CompactReply


class SharedRead(CompactReply):
    """Replace per-candidate attention with two learned queries over square features."""

    def __init__(self, passes=2):
        super().__init__(passes=passes)
        # A fixed learned query times a linear key map is itself a linear map.
        # Each row of this weight matrix is a query. Bias cancels in softmax.
        self.key = nn.Linear(self.cfg.dim, 2, bias=False)

    def __call__(self, pieces, aux, moves, legal, refine=True):
        x = self.features(pieces, aux)
        b, n, _ = moves.shape
        batch = mx.arange(b)[:, None]
        safe = mx.where(legal[:, :, None], moves, 0)
        start, end = x[batch, safe[:, :, 0]], x[batch, safe[:, :, 1]]
        direct = (self.pq(start) * self.pk(end)).sum(-1) / (32**0.5)
        value = self.v3(nn.gelu(self.v2(nn.gelu(self.v1(x)).reshape(b, -1)))).squeeze(-1)

        reads = self.key(x).transpose(0, 2, 1)  # [batch, 2, 64] regardless of move count
        if refine:
            summary = mx.softmax(reads, axis=-1) @ self.content(x)
            move = self.query(mx.concatenate([start, end], axis=-1))
            shared = mx.broadcast_to(summary.reshape(b, 1, 64), move.shape)
            evidence = mx.concatenate([move, shared], axis=-1)
            direct = direct + self.delta(nn.silu(self.judge(evidence))).squeeze(-1)

        # Only the diagnostic view has a move axis. Neither read depends on a move.
        diagnostic = mx.broadcast_to(reads[:, None], (b, n, 2, 64))
        return mx.where(legal, direct, -1e9), value, diagnostic
