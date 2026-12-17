"""Frozen Reply readout comparisons for development boards."""

import mlx.core as mx

from ..models.latent import policy_from_features


class _SharedJudge:
    """Forward the existing readout unchanged until the judge receives evidence."""

    def __init__(self, player, legal):
        self.player = player
        self.legal = legal

    def __getattr__(self, name):
        return getattr(self.player, name)

    def judge(self, evidence):
        query, summaries = mx.split(evidence, 2, axis=-1)
        # The last axis packs two separate 32-channel summaries. Reduce moves only.
        keep = self.legal[..., None]
        total = mx.where(keep, summaries, 0).sum(axis=1, keepdims=True)
        count = mx.maximum(keep.sum(axis=1, keepdims=True), 1)
        shared = mx.broadcast_to(total / count, summaries.shape)
        return self.player.judge(mx.concatenate([query, shared], axis=-1))


class ReplyProbe:
    """Compare shared summaries, original refinement and direct scores.

    The caller supplies a frozen player. Each call retains the original value
    and raw reply attention logits. Sharing tests reliance, with no speedup.
    """

    def __init__(self, player, mode="mean"):
        if mode not in ("mean", "exact", "direct"):
            raise ValueError("Expected mean, exact or direct")
        self.player = player
        self.mode = mode

    def __call__(self, pieces, aux, moves, legal):
        if self.mode == "direct":
            return self.player(pieces, aux, moves, legal, refine=False)
        x = self.player.features(pieces, aux)
        head = _SharedJudge(self.player, legal) if self.mode == "mean" else self.player
        return policy_from_features(head, x, moves, legal)
