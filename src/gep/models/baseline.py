"""Pawn by Deven Joshi, adapted for legal candidates. See licenses/Pawn.txt."""
import mlx.core as mx
import mlx.nn as nn

from .backbone import Config, Pawn


class PawnBaseline(Pawn):
    """Original 942,057-parameter Pawn with the same move interface as ReplyModel."""

    def __init__(self):
        super().__init__(Config())

    def full_logits(self, pieces, aux):
        """Return all 4096 from/to logits and the mover's value logit."""
        x = self.piece(pieces) + self.square
        x = x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None]
        x = x.astype(self.blocks[0].qkv.weight.dtype)
        for block in self.blocks:
            x = block(x, self.templates)
        # Keep the original head precision even when the blocks use bfloat16.
        x = self.norm(x.astype(self.pq.weight.dtype))
        policy = self.pq(x) @ self.pk(x).transpose(0, 2, 1) * self.cfg.policy_dim**-0.5
        value = nn.gelu(self.v2(nn.gelu(self.v1(x)).reshape(x.shape[0], -1)))
        return policy.reshape(x.shape[0], -1), self.v3(value).squeeze(-1)

    def __call__(self, pieces, aux, moves, legal):
        """Gather candidates in input order. Pawn has no reply head."""
        policy, value = self.full_logits(pieces, aux)
        indices = moves[..., 0].astype(mx.int32) * 64 + moves[..., 1]
        scores = mx.take_along_axis(policy, indices, axis=1)
        return mx.where(legal, scores, -1e9), value, None
