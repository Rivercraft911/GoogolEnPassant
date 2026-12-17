"""One Echo read per move, plus an eight-slot policy shared across all moves."""

import mlx.core as mx
import mlx.nn as nn

from .echo import EchoModel


class EchoWorkspace(EchoModel):
    """Keep Echo's board passes and spend the second read on shared slots.

    rounds counts workspace updates. Zero gives the one-read Echo policy.
    refine=False returns only the direct move scores. With refine=True,
    move_read=False keeps the workspace but omits Echo's move correction.
    """

    def __init__(self, rounds=2):
        super().__init__(rounds=1)
        if rounds not in (0, 1, 2):
            raise ValueError("Expected 0, 1 or 2 workspace rounds")
        self.rounds = rounds
        self.slots = mx.random.normal((8, 64)) * .25
        self.before = nn.RMSNorm(32)
        self.after = nn.RMSNorm(32)
        self.write = nn.Linear(32, 32, bias=False)
        self.gain = mx.full((8,), .25)

    def _workspace(self, key, content, source, target):
        b = key.shape[0]
        h = self.slots.reshape(8, 2, 32).transpose(1, 0, 2)
        h = mx.broadcast_to(h, (b, 2, 8, 32))
        for _ in range(self.rounds):
            q = self.before(h)
            # The same projection writes slot keys and the final square probes.
            keys = mx.concatenate([key, self.write(q)], axis=2)
            values = mx.concatenate([content, q], axis=2)
            read = mx.fast.scaled_dot_product_attention(q, keys, values, scale=32**-.5)
            h = h + self.exchange(read[:, ::-1])

        # Each pair of slot maps gives one outer product. Evaluate just the
        # selected move entries, sharing the direct policy's endpoint vectors.
        probes = self.write(self.after(h)).transpose(0, 1, 3, 2)
        src = (source @ probes[:, 0]) * (32**-.5)
        dst = (target @ probes[:, 1]) * (32**-.5)
        return (self.gain * mx.tanh(src) * dst).sum(-1) * (8**-.5)

    def __call__(self, pieces, aux, moves, legal, refine=True, move_read=True):
        x = self.features(pieces, aux)
        b, n, _ = moves.shape
        rows = mx.arange(b)[:, None]
        start, end = (x[rows, mx.where(legal, moves[:, :, i], 0)] for i in (0, 1))
        source, target = self.pq(start), self.pk(end)
        direct = (source * target).sum(-1) * (32**-.5)
        v = nn.gelu(self.v1(x)).reshape(b, -1)
        value = self.v3(nn.gelu(self.v2(v))).squeeze(-1)

        def heads(t):
            return t.reshape(b, t.shape[1], 2, 32).transpose(0, 2, 1, 3)

        key = heads(self.key(x))
        content = mx.broadcast_to(self.content(x)[:, None], (b, 2, 64, 32))
        q = heads(self.query(mx.concatenate([start, end], axis=-1)))
        scores = (q @ key.transpose(0, 1, 3, 2)) * (32**-.5)
        if refine and move_read:
            summary = mx.softmax(scores, axis=-1) @ content
            evidence = mx.concatenate([q, summary], axis=-1)
            evidence = evidence.transpose(0, 2, 1, 3).reshape(b, n, 128)
            direct = direct + self.delta(nn.silu(self.judge(evidence))).squeeze(-1)
        if refine and self.use_slots and self.rounds:
            direct = direct + self._workspace(key, content, source, target)
        return mx.where(legal, direct, -1e9), value, scores.transpose(0, 2, 1, 3)
