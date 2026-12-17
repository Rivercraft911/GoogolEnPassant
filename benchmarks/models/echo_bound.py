"""Soft coupling of candidate-specific reply endpoints for frozen Echo."""

import mlx.core as mx
import mlx.nn as nn

from gep.models.echo import EchoModel


class BoundReply(nn.Module):
    """Learn a compatibility function from each move and two soft endpoints.

    All legal moves participate. Direction balances the two reads, source to
    destination then back. No future position, branch or extra model is needed.
    The two maps are latent evidence, not calibrated legal reply probabilities.
    """

    def __init__(self):
        super().__init__()
        self.source = nn.Linear(96, 8, bias=False)
        self.target = nn.Linear(96, 8, bias=False)
        self.judge = nn.Linear(80, 4)
        self.delta = nn.Linear(4, 1, bias=False)
        self.delta.weight = mx.zeros_like(self.delta.weight)

    @staticmethod
    def _unit(x):
        return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-5)

    @staticmethod
    def endpoints(source, target, reply, bind=True):
        """Use the soft source to refine the target and pass the evidence back."""
        src, dst = reply[:, :, 0], reply[:, :, 1]
        s = mx.softmax(src, axis=-1) @ source
        if bind:
            dst = dst + (s @ target.transpose(0, 2, 1)) * (8 ** -.5)
        t = mx.softmax(dst, axis=-1) @ target
        if bind:
            src = src + (t @ source.transpose(0, 2, 1)) * (8 ** -.5)
            s = mx.softmax(src, axis=-1) @ source
        return s, t

    def __call__(self, z, moves, legal, logits, reply, bind=True):
        """Accept a cached EchoBound.encode tuple and return legal policy logits."""
        source = self._unit(self.source(z))
        target = self._unit(self.target(z))
        rows = mx.arange(z.shape[0])[:, None]
        endpoints = mx.where(legal[:, :, None], moves, 0)
        a = source[rows, endpoints[:, :, 0]]
        b = target[rows, endpoints[:, :, 1]]
        s, t = self.endpoints(source, target, reply, bind)
        # All four vectors and all six pairwise products. The first two are
        # the proposed move; the last two summarize candidate-dependent replies.
        evidence = mx.concatenate([a, b, s, t, a*b, a*s, a*t, b*s, b*t, s*t], axis=-1)
        change = self.delta(nn.silu(self.judge(evidence))).squeeze(-1)
        return mx.where(legal, logits + change, -1e9)


class EchoBound(EchoModel):
    """Opt-in reranker. Freeze the original Echo or train from its cached reads."""

    def __init__(self):
        super().__init__()
        self.bound = BoundReply()

    @classmethod
    def from_echo(cls, path):
        echo = EchoModel()
        echo.load_weights(str(path), strict=True)
        net = cls()
        net.update(echo.parameters())
        return net

    def features(self, pieces, aux):
        # The internal read passes the existing representation into Echo's
        # unmodified scorer, so both paths share one board encoding.
        if aux is None:
            if pieces.ndim != 3 or pieces.shape[1:] != (64, 96):
                raise ValueError("Expected encoded Echo board with 64 square vectors")
            return pieces
        return super().features(pieces, aux)

    def encode(self, pieces, aux, moves, legal):
        """Cache (board features, moves, legal, original logits, reply scores)."""
        z = self.features(pieces, aux)
        logits, _, reply = super().__call__(z, None, moves, legal)
        return z, moves, legal, logits, reply

    def __call__(self, pieces, aux, moves, legal, refine=True, bind=True, adjust=True):
        if not (refine and adjust):
            return super().__call__(pieces, aux, moves, legal, refine=refine)
        z = self.features(pieces, aux)
        logits, value, reply = super().__call__(z, None, moves, legal)
        return self.bound(z, moves, legal, logits, reply, bind=bind), value, reply
