"""Compare a move-to-board update with Echo, centered Echo 2 and a third pass."""

import mlx.core as mx
import mlx.nn as nn

from benchmarks.models.echo2 import Echo2, _Readout
from benchmarks.models.scale_family import ScaledEcho
from benchmarks.models.widen import SIZES
from benchmarks.training.split_qkv import _SplitFeatures, _block
from gep.models.backbone import sightlines
from gep.models.echo import EchoModel


SPRINT = ("echo", "feedback", "reinject", "depth_mix", "endpoints", "registers")


class _Echo(_SplitFeatures, ScaledEcho):
    """Keep the release constructor's random draw order at each width."""

    def __init__(self, size):
        if size == "blunder":
            EchoModel.__init__(self)
        else:
            super().__init__(SIZES[size])


class _Centered(_Echo, Echo2):
    """Use Echo2's scorer at all three widths."""

    def __init__(self, size):
        super().__init__(size)
        self.pool = "policy"
        self.centered = True
        self.pair = mx.zeros((16, 16))


class _BoardReadout(_Readout):
    """Run the shared Echo head on an already computed board."""

    def __init__(self, model, board):
        super().__init__(model)
        self.board = board

    def features(self, pieces, aux):
        return self.norm(self.board.astype(self.pq.weight.dtype))


def _pool(hidden, logits, moves, legal):
    """Sum the policy-weighted judge features separately at sources and targets."""
    scores = mx.where(legal, mx.stop_gradient(logits), -mx.inf)
    weights = mx.softmax(mx.where(legal.any(axis=1, keepdims=True), scores, 0.), axis=1)
    messages = mx.where(legal[..., None], weights[..., None] * hidden, 0.)
    # GPU scatter-add can sum overlapping moves in a different order on replay.
    # A small incidence matrix makes the reduction order reproducible.
    squares = mx.arange(64)[None, :, None]
    endpoints = mx.where(legal[..., None], moves, 0)
    source = (squares == endpoints[:, None, :, 0]).astype(messages.dtype) @ messages
    target = (squares == endpoints[:, None, :, 1]).astype(messages.dtype) @ messages
    return mx.concatenate([source, target], axis=-1)


class _Feedback(_Echo):
    """Use the first policy to send each move's evidence to its two squares."""

    def __init__(self, size):
        super().__init__(size)
        self.feedback_down = nn.Linear(64, 8, bias=False)
        self.feedback_up = nn.Linear(8, self.cfg.dim, bias=False)
        self.feedback_up.weight = mx.zeros_like(self.feedback_up.weight)

    def __call__(self, pieces, aux, moves, legal, refine=True, *, feedback=True, with_hidden=False):
        if not feedback:
            return super().__call__(pieces, aux, moves, legal, refine=refine, with_hidden=with_hidden)
        x = self.piece(pieces) + self.square
        x = x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None]
        x = x.astype(self.blocks[0].qkv.weight.dtype)
        masks = sightlines(pieces).astype(x.dtype)

        def bias(mix):
            learned = self.templates(mix[..., :16])
            return self._relative(learned) + mix[..., 16:] @ masks

        for block in self.blocks:
            x = _block(block, x, bias)
        first = _BoardReadout(self, x)
        policy, _, _ = EchoModel.__call__(first, pieces, aux, moves, legal)
        pooled = _pool(first.hidden, policy, moves, legal)
        x = x + self.feedback_up(self.feedback_down(pooled)).astype(x.dtype)

        for block in self.blocks:
            x = _block(block, x, bias)
        return EchoModel.__call__(_BoardReadout(self, x), pieces, aux, moves, legal,
                                  refine, with_hidden=with_hidden)


def build(size, variant):
    """Store size and variant with each checkpoint. Echo and repeat share tensors."""
    if size not in ("blunder", "book", "holyhell"):
        raise ValueError(f"Unknown size {size!r}")
    if variant in ("memory", "corner"):
        from benchmarks.models.rev2_memory import build_memory
        return build_memory(size, variant)
    if variant in ("sink", "fixed_sink"):
        from benchmarks.models.rev2_attention import build_attention
        return build_attention(size, variant)
    if variant == "centered":
        return _Centered(size)
    if variant == "feedback":
        return _Feedback(size)
    if variant in SPRINT[2:]:
        from benchmarks.models.rev2_sprint import build_experiment
        return build_experiment(size, variant)
    if variant not in ("echo", "repeat"):
        raise ValueError(f"Unknown variant {variant!r}")
    model = _Echo(size)
    if variant == "repeat":
        model.passes = 3
    return model
