"""Compare the leading two moves by rereading the shared latent workspace."""

import mlx.core as mx
import mlx.nn as nn

from .echo_recall import EchoRecall
from .echo_workspace import EchoWorkspace


class PairMargin(nn.Module):
    """A symmetric gate on an antisymmetric difference. Zero initial margin."""

    def __init__(self):
        super().__init__()
        self.gate = mx.ones((256,))
        self.score = mx.zeros((256,))

    def __call__(self, features):
        if features.ndim != 3 or features.shape[1:] != (2, 256):
            raise ValueError("Expected two 256-component candidate vectors per position")
        left, right = features[:, 0], features[:, 1]
        gate = 2 * mx.sigmoid(self.gate * .5 * (left + right))
        return ((left - right) * gate * self.score).sum(axis=-1)


class Duel(EchoWorkspace):
    """Reuse EchoWorkspace for one joint read by the two best legal moves.

    Only duel.gate and duel.score are new. Train them from cached pair_features
    while keeping the original scorer fixed. compare=False bypasses this step.
    latent=False uses a matched margin on the original board features.
    """

    def __init__(self, rounds=2):
        super().__init__(rounds=rounds)
        self.duel = PairMargin()

    @classmethod
    def from_workspace(cls, path, rounds=2):
        source = EchoWorkspace(rounds=rounds)
        source.load_weights(str(path), strict=True)
        model = cls(rounds=rounds)
        model.update(source.parameters())
        return model

    @staticmethod
    def adjust(logits, legal, indices, d):
        """Apply +d/2 and -d/2. Reversing indices and d gives the same policy."""
        b, width = logits.shape
        if width < 2:
            return logits
        if legal.shape != logits.shape or indices.shape != (b, 2) or d.shape != (b,):
            raise ValueError("Expected one legal mask, two indices and a margin per position")
        slots = mx.arange(width)[None, :]
        left = legal & (slots == indices[:, :1])
        right = legal & (slots == indices[:, 1:])
        valid = left.any(axis=1) & right.any(axis=1) & (indices[:, 0] != indices[:, 1])
        shift = mx.where(valid, .5 * d, 0.)[:, None]
        return logits + mx.where(left, shift, mx.where(right, -shift, 0.))

    def _context(self, z, moves, legal):
        rows = mx.arange(z.shape[0])[:, None]
        endpoints = mx.where(legal[:, :, None], moves, 0)
        start, end = (z[rows, endpoints[:, :, i]] for i in (0, 1))

        def heads(t):
            return t.reshape(t.shape[0], t.shape[1], 2, 32).transpose(0, 2, 1, 3)

        key = heads(self.key(z))
        content = mx.broadcast_to(self.content(z)[:, None], (z.shape[0], 2, 64, 32))
        q = heads(self.query(mx.concatenate([start, end], axis=-1)))
        scores = (q @ key.transpose(0, 1, 3, 2)) * (32**-.5)
        summary = mx.softmax(scores, axis=-1) @ content
        # Use the same two-sided slot update as EchoRecall without its gates.
        slots, probes = EchoRecall._slots(self, key, content)
        return start, end, scores, (key, content, q, summary, slots, probes, endpoints)

    def _contrast(self, context, indices, latent):
        key, content, q, summary, slots, probes, endpoints = context
        pair = indices[:, None, :, None]
        q = mx.take_along_axis(q, pair, axis=2)
        summary = mx.take_along_axis(summary, pair, axis=2)
        if latent:
            # Each endpoint asks the slots about the evidence that distinguishes
            # its opposite endpoint from the rival's. Then revisit the 64 squares.
            difference = summary - summary[:, :, ::-1]
            query = self.before(q + self.exchange(difference[:, ::-1]))
            weights = mx.softmax((query @ probes) * (32**-.5), axis=-1)
            recall = (weights - 1. / slots.shape[2]) @ slots
            query = self.before(query + self.exchange(recall[:, ::-1]))
            scores = (query @ key.transpose(0, 1, 3, 2)) * (32**-.5)
            second = mx.softmax(scores, axis=-1) @ content
        else:
            # Equal-width control with only first-pass vectors. Each move
            # contributes its own source and target square keys to the gate.
            squares = mx.take_along_axis(endpoints, indices[:, :, None], axis=1)
            recall, second = (mx.take_along_axis(key, squares[:, None, :, i, None], axis=2)
                              for i in (0, 1))
        evidence = mx.stack([q, summary, recall, second], axis=3)
        evidence = evidence * mx.rsqrt(mx.mean(evidence * evidence, axis=-1, keepdims=True) + 1e-5)
        return evidence.transpose(0, 2, 1, 3, 4).reshape(q.shape[0], 2, 256)

    def pair_features(self, z, moves, legal, indices, latent=True):
        """Return [B,2,256] frozen features for indices into the padded move list."""
        if indices.shape != (z.shape[0], 2):
            raise ValueError("Expected two move indices per position")
        return self._contrast(self._context(z, moves, legal)[3], indices, latent)

    def policy_context(self, z, moves, legal):
        """Compute the frozen policy and the shared inputs to both pair comparisons."""
        b, n, _ = moves.shape
        start, end, scores, context = self._context(z, moves, legal)
        _, _, q, summary, _, probes, _ = context
        source, target = self.pq(start), self.pk(end)
        direct = (source * target).sum(-1) * (32**-.5)
        evidence = mx.concatenate([q, summary], axis=-1).transpose(0, 2, 1, 3).reshape(b, n, 128)
        direct = direct + self.delta(nn.silu(self.judge(evidence))).squeeze(-1)
        src = (source @ probes[:, 0]) * (32**-.5)
        dst = (target @ probes[:, 1]) * (32**-.5)
        direct = direct + (self.gain * mx.tanh(src) * dst).sum(-1) * (8**-.5)
        logits = mx.where(legal, direct, -1e9)
        return logits, scores, context

    def __call__(self, pieces, aux, moves, legal, refine=True, move_read=True, compare=True, latent=True):
        if not (compare and refine and move_read and self.use_slots and self.rounds and moves.shape[1] >= 2):
            return super().__call__(pieces, aux, moves, legal, refine=refine, move_read=move_read)
        z = self.features(pieces, aux)
        b = z.shape[0]
        logits, scores, context = self.policy_context(z, moves, legal)
        indices = mx.argsort(-logits, axis=1)[:, :2].astype(mx.int32)
        d = self.duel(self._contrast(context, indices, latent))
        value = self.v3(nn.gelu(self.v2(nn.gelu(self.v1(z)).reshape(b, -1)))).squeeze(-1)
        return self.adjust(logits, legal, indices, d), value, scores.transpose(0, 2, 1, 3)


class FlatDuel(Duel):
    """Use first-read features when playing the matched control checkpoint."""

    def __call__(self, pieces, aux, moves, legal, refine=True, move_read=True, compare=True):
        return super().__call__(pieces, aux, moves, legal, refine, move_read, compare, latent=False)
