"""Candidate-specific rereading with four shared scratch slots."""

import mlx.core as mx
import mlx.nn as nn

from .backbone import David


class EchoModel(David):
    """Two endpoint queries exchange evidence before reading the board again."""

    def __init__(self, rounds=2, use_slots=True):
        super().__init__()
        if rounds not in (1, 2):
            raise ValueError("Expected one or two reads")
        self.rounds = rounds
        self.use_slots = use_slots
        self.blocks = self.blocks[:4]
        self.cfg.layers = 4
        self.passes = 2
        self.cfg.value_dim = 4
        self.v1 = nn.Linear(96, 4)
        self.v2 = nn.Linear(64 * 4, 32)
        self.v3 = nn.Linear(32, 1)

        self.query = nn.Linear(192, 64)
        self.key = nn.Linear(96, 64)
        self.content = nn.Linear(96, 32)
        self.slots = mx.random.normal((4, 64)) * 0.5
        self.exchange = nn.Linear(32, 32, bias=False)
        self.judge = nn.Linear(128, 32)
        self.delta = nn.Linear(32, 1, bias=False)

    def __call__(self, pieces, aux, moves, legal, refine=True, *, with_hidden=False):
        if with_hidden and not refine:
            raise ValueError("Move features require the judge")
        x = self.features(pieces, aux)
        b, n, _ = moves.shape
        rows = mx.arange(b)[:, None]
        start, end = (x[rows, mx.where(legal, moves[:, :, i], 0)] for i in (0, 1))
        direct = (self.pq(start) * self.pk(end)).sum(-1) * (32**-0.5)
        v = nn.gelu(self.v1(x)).reshape(b, -1)
        value = self.v3(nn.gelu(self.v2(v))).squeeze(-1)

        def heads(t):
            return t.reshape(b, t.shape[1], 2, 32).transpose(0, 2, 1, 3)

        keys = heads(self.key(x))
        content = mx.broadcast_to(self.content(x)[:, None], (b, 2, 64, 32))
        q = heads(self.query(mx.concatenate([start, end], axis=-1)))
        if self.rounds == 2:
            if self.use_slots:
                slots = mx.broadcast_to(self.slots, (b, 4, 64))
                q = mx.concatenate([q, heads(slots)], axis=2)
            first = (q @ keys.transpose(0, 1, 3, 2)) * (32**-0.5)
            read = mx.softmax(first, axis=-1) @ content
            # Each endpoint receives the other endpoint's evidence.
            q = q + self.exchange(read[:, ::-1])
            if self.use_slots:
                # Slots store a board summary under the updated query.
                keys = mx.concatenate([keys, q[:, :, n:]], axis=2)
                content = mx.concatenate([content, read[:, :, n:]], axis=2)
                q = q[:, :, :n]

        scores = (q @ keys.transpose(0, 1, 3, 2)) * (32**-0.5)
        if refine:
            summary = mx.softmax(scores, axis=-1) @ content
            evidence = mx.concatenate([q, summary], axis=-1)
            evidence = evidence.transpose(0, 2, 1, 3).reshape(b, n, 128)
            hidden = nn.silu(self.judge(evidence))
            direct = direct + self.delta(hidden).squeeze(-1)
        reply = scores[:, :, :, :64].transpose(0, 2, 1, 3)
        outputs = mx.where(legal, direct, -1e9), value, reply
        return (*outputs, hidden) if with_hidden else outputs


class EchoSingle(EchoModel):
    """Train the one-read control from scratch, keeping both passes through the board."""

    def __init__(self):
        super().__init__(rounds=1, use_slots=False)
        # Construct the full model first so all retained weights start identically.
        # Neither the scratch slots nor the exchange projection is used in one read.
        del self.slots
        del self.exchange
