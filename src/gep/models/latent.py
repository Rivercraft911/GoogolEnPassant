"""Joint tactical predictions from frozen ReplyModel tokens and root geometry."""
import mlx.core as mx
import mlx.nn as nn
from .backbone import BETWEEN
from .backbone import _SQ, _EYE, _KING, _KNIGHT, _pressure, _zone


def policy_from_features(player, x, moves, legal):
    """The refined ReplyModel readout. Use full precision features for exact parity."""
    b, n, _ = moves.shape
    batch = mx.arange(b)[:, None]
    start, end = x[batch, moves[:, :, 0]], x[batch, moves[:, :, 1]]
    direct = (player.pq(start) * player.pk(end)).sum(-1) / (32**0.5)
    value = player.v3(nn.gelu(player.v2(nn.gelu(player.v1(x)).reshape(b, -1)))).squeeze(-1)
    q = player.query(mx.concatenate([start, end], axis=-1)).reshape(b, n, 2, 32)
    k = player.key(x).reshape(b, 64, 2, 32)
    reply = (q.transpose(0, 2, 1, 3) @ k.transpose(0, 2, 3, 1)) / (32**0.5)
    reply = reply.transpose(0, 2, 1, 3)
    weights = mx.softmax(reply, axis=-1).reshape(b, n*2, 64)
    summary = (weights @ player.content(x)).reshape(b, n, 64)
    evidence = mx.concatenate([q.reshape(b, n, 64), summary], axis=-1)
    direct = direct + player.delta(nn.silu(player.judge(evidence))).squeeze(-1)
    return mx.where(legal, direct, -1e9), value, reply


class DualHead(nn.Module):
    """A move state rereads the same board using the same parameters each round."""
    def __init__(self, rounds=2):
        super().__init__()
        if rounds not in (1, 2):
            raise ValueError('rounds must be 1 or 2')
        self.rounds = rounds
        self.square = nn.Linear(141, 80)
        self.square_norm = nn.LayerNorm(80)
        self.kv = nn.Linear(80, 128)
        self.roles = nn.Linear(7, 4, bias=False)
        self.move = nn.Linear(330, 96)
        self.query = nn.Linear(96, 64)
        self.read = nn.Linear(164, 96)
        self.transition = nn.Linear(96, 96)
        self.norm = nn.LayerNorm(96)
        self.hidden = nn.Linear(96, 48)
        self.out = nn.Linear(48, 3)

    def __call__(self, player, pieces, aux, moves, legal):
        return self.from_features(player.features(pieces, aux), pieces, moves, legal)

    def from_features(self, x, pieces, moves, legal):
        x = mx.stop_gradient(x.astype(mx.float32))
        b, n, _ = moves.shape
        row = mx.arange(b)[:, None]
        src, dst = (mx.where(legal, moves[:, :, i], 0) for i in (0, 1))
        us = mx.argmax(pieces == 6, axis=1)
        them = mx.argmax(pieces == 12, axis=1)
        blocks = ((pieces != 0).astype(mx.float32) @ BETWEEN).reshape(b, 64, 64)
        clear = blocks == 0
        ids = _EYE[pieces]
        control = _pressure(pieces[:, :, None], clear, _SQ)
        counts = control.astype(mx.float32).transpose(0, 2, 1) @ ids[:, :, 1:]
        own, opp = counts[:, :, :6].sum(-1), counts[:, :, 6:].sum(-1)
        our_ring, their_ring = _KING[us], _KING[them]
        ours = our_ring & (opp == 0) & ((pieces == 0) | (pieces > 6))
        theirs = their_ring & (own == 0) & (pieces <= 6)
        extra = mx.stack([own, opp, ours, theirs], -1)
        geo = mx.concatenate([ids, counts, _zone(us, blocks, row),
                              _zone(them, blocks, row), extra], -1)
        z = self.square_norm(nn.silu(self.square(mx.concatenate([x, 3.*geo], -1))))

        # Destination pressure uses the unchanged occupancy. These are estimates,
        # e.g. a discovered check is not encoded by the direct ray indicator.
        aimed = _pressure(pieces[row, src][:, :, None], clear[row, dst], dst)
        ray = mx.take_along_axis(aimed, them[:, None, None], axis=2)
        role = mx.stack([src[:, :, None] == _SQ, dst[:, :, None] == _SQ,
                         control[row, src], control[row, dst], aimed,
                         _KING[dst], _KNIGHT[dst]], -1)
        bias = self.roles(role.astype(mx.float32)).transpose(0, 3, 1, 2)
        rings = mx.stack([our_ring, their_ring, ours, theirs], -1).astype(mx.float32)
        coverage = aimed.astype(mx.float32) @ rings
        flights = mx.broadcast_to(rings[:, :, 2:].sum(1, keepdims=True), (b, n, 2))
        support = mx.stack([own[row, dst] - control[row, src, dst].astype(mx.float32),
                            opp[row, dst] - counts[row, dst, 11], their_ring[row, dst]], -1)
        hints = mx.concatenate([6.*ray, 2.*coverage, 2.*flights, 3.*support], -1)
        kings = [mx.broadcast_to(z[row, sq[:, None]], (b, n, 80)) for sq in (us, them)]
        h = nn.silu(self.move(mx.concatenate([z[row, src], z[row, dst], *kings, hints], -1)))
        k, v = mx.split(self.kv(z), 2, axis=-1)
        k = k.reshape(b, 64, 4, 16).transpose(0, 2, 3, 1)
        v = v.reshape(b, 64, 4, 16).transpose(0, 2, 1, 3)
        for _ in range(self.rounds):
            q = self.query(h).reshape(b, n, 4, 16).transpose(0, 2, 1, 3)
            scores = .25 * (q @ k) + bias
            context = mx.softmax(scores, axis=-1) @ v
            evidence = mx.concatenate([h, context.transpose(0, 2, 1, 3).reshape(b, n, 64),
                                       scores.max(-1).transpose(0, 2, 1)], -1)
            h = self.norm(h + self.transition(nn.silu(self.read(evidence))))
        logits = self.out(nn.silu(self.hidden(h)))
        # Channels are our immediate mate, their immediate mate, forcing move.
        return tuple(mx.where(legal, logits[:, :, i], -20.) for i in range(3))
