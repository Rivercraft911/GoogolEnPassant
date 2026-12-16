"""Use each move's first board read to query the shared EchoWorkspace slots."""

import mlx.core as mx
import mlx.nn as nn

from .echo_workspace import EchoWorkspace


class EchoRecall(EchoWorkspace):
    """A second read per candidate over eight slots, using 64 new gates.

    All base parameters retain their original names. rounds counts shared
    workspace updates. Setting recall=False disables just the second read.
    """

    def __init__(self, rounds=2):
        super().__init__(rounds=rounds)
        self.recall_gate = mx.zeros((2, 32))

    @classmethod
    def from_workspace(cls, path, rounds=2):
        """Warm-start strictly from EchoWorkspace weights with closed gates."""
        source = EchoWorkspace(rounds=rounds)
        source.load_weights(str(path), strict=True)
        model = cls(rounds=rounds)
        model.update(source.parameters())
        return model

    def _slots(self, key, content):
        h = self.slots.reshape(8, 2, 32).transpose(1, 0, 2)
        h = mx.broadcast_to(h, (key.shape[0], 2, 8, 32))
        for _ in range(self.rounds):
            q = self.before(h)
            keys = mx.concatenate([key, self.write(q)], axis=2)
            values = mx.concatenate([content, q], axis=2)
            read = mx.fast.scaled_dot_product_attention(q, keys, values, scale=32**-.5)
            h = h + self.exchange(read[:, ::-1])
        values = self.after(h)
        return values, self.write(values).transpose(0, 1, 3, 2)

    def _recall(self, q, summary, slots, probes):
        # Each endpoint consults the other endpoint's first read. Its second
        # read shares the workspace projections and visits only eight slots.
        query = self.before(q + self.exchange(summary[:, ::-1]))
        weights = mx.softmax((query @ probes) * (32**-.5), axis=-1)
        # Center around uniform attention. Identical slots add no evidence.
        return (weights - 1. / slots.shape[2]) @ slots

    def __call__(self, pieces, aux, moves, legal, refine=True, move_read=True, recall=True):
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
        active = refine and self.use_slots and self.rounds > 0
        if active:
            slots, probes = self._slots(key, content)
        if refine and move_read:
            summary = mx.softmax(scores, axis=-1) @ content
            if active and recall:
                read = self._recall(q, summary, slots, probes)
                summary = summary + mx.tanh(self.recall_gate)[None, :, None, :] * read
            evidence = mx.concatenate([q, summary], axis=-1)
            evidence = evidence.transpose(0, 2, 1, 3).reshape(b, n, 128)
            direct = direct + self.delta(nn.silu(self.judge(evidence))).squeeze(-1)
        if active:
            src = (source @ probes[:, 0]) * (32**-.5)
            dst = (target @ probes[:, 1]) * (32**-.5)
            direct = direct + (self.gain * mx.tanh(src) * dst).sum(-1) * (8**-.5)
        return mx.where(legal, direct, -1e9), value, scores.transpose(0, 2, 1, 3)
