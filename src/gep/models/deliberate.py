"""A small shared workspace produces a board-specific, low-rank move policy."""

import mlx.core as mx
import mlx.nn as nn

from .backbone import David


class Workspace(nn.Module):
    """Each slot can consult the board and all slots from the previous round."""

    def __init__(self):
        super().__init__()
        self.slots = mx.random.normal((8, 64)) * 0.25
        # Board keys, values and two 32-wide endpoint embeddings in one pass.
        self.board = nn.Linear(96, 192, bias=False)
        self.before = nn.RMSNorm(64)
        self.qkv = nn.Linear(64, 192, bias=False)
        self.mix = nn.Linear(64, 64, bias=False)
        self.middle = nn.RMSNorm(64)
        self.up = nn.Linear(64, 256, bias=False)
        self.down = nn.Linear(128, 64, bias=False)
        self.after = nn.RMSNorm(64)
        self.write = nn.Linear(64, 64, bias=False)

    def __call__(self, x, rounds):
        b = x.shape[0]
        key, value, endpoints = mx.split(self.board(x), 3, axis=-1)
        h = mx.broadcast_to(self.slots, (b, 8, 64))

        def heads(t):
            return t.reshape(b, -1, 2, 32).transpose(0, 2, 1, 3)

        for _ in range(rounds):
            q, k, v = mx.split(self.qkv(self.before(h)), 3, axis=-1)
            keys = heads(mx.concatenate([key, k], axis=1))
            values = heads(mx.concatenate([value, v], axis=1))
            read = mx.fast.scaled_dot_product_attention(heads(q), keys, values, scale=32**-0.5)
            h = h + self.mix(read.transpose(0, 2, 1, 3).reshape(b, 8, 64))
            gate, content = mx.split(self.up(self.middle(h)), 2, axis=-1)
            h = h + self.down(nn.silu(gate) * content)

        # Each slot writes a pair of square maps. Their outer product is one
        # rank-one contribution to the 64 x 64 move matrix.
        probes = self.write(self.after(h))
        maps = (heads(endpoints) @ heads(probes).transpose(0, 1, 3, 2)) * (32**-0.5)
        return (mx.tanh(maps[:, 0]) @ maps[:, 1].transpose(0, 2, 1)) * (8**-0.5)


class DeliberateModel(David):
    """Compare zero, one or two workspace rounds with a single set of weights."""

    def __init__(self, rounds=2):
        super().__init__()
        if rounds not in (0, 1, 2):
            raise ValueError("Expected 0, 1 or 2 workspace rounds")
        self.rounds = rounds
        self.workspace = Workspace()

    def __call__(self, pieces, aux, moves, legal):
        x = self.features(pieces, aux)
        grid = (self.pq(x) @ self.pk(x).transpose(0, 2, 1)) * (32**-0.5)
        if self.rounds:
            grid = grid + self.workspace(x, self.rounds)
        v = nn.gelu(self.v2(nn.gelu(self.v1(x)).reshape(x.shape[0], -1)))
        value = self.v3(v).squeeze(-1)

        rows = mx.arange(x.shape[0])[:, None]
        src, dst = (mx.where(legal, moves[:, :, i], 0) for i in (0, 1))
        policy = mx.where(legal, grid[rows, src, dst], -1e9)
        # Diagnostic slices through the score matrix, not predictions of replies.
        axes = mx.stack([grid[rows, src], grid.transpose(0, 2, 1)[rows, dst]], axis=2)
        return policy, value, axes


class CompactModel(DeliberateModel):
    """Reuse four transformer blocks twice, retaining all eight workspace slots."""

    def __init__(self, rounds=2):
        super().__init__(rounds)
        self.blocks = self.blocks[:4]
        self.cfg.layers = 4
        self.passes = 2
