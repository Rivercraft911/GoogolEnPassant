"""Give each board attention head a zero-value alternative to reading squares.

Inspired by the per-head softmax sinks in gpt-oss.
https://deploymentsafety.openai.com/gpt-oss/architecture
"""

import mlx.core as mx

from benchmarks.models.rev2 import _Echo
from benchmarks.models.widen import SIZES


class _SinkEcho(_Echo):
    def __init__(self, size, learned):
        super().__init__(size)
        self.experiment_sink = mx.zeros((len(self.blocks), self.cfg.heads)) if learned else None

    def features(self, boards, aux):
        # The same logit per block and head competes with all 64 squares on
        # both passes. MLX requires its compute dtype to match the queries.
        sinks = self.experiment_sink
        if sinks is None:
            sinks = mx.zeros((len(self.blocks), self.cfg.heads))
        sinks = sinks.astype(self.blocks[0].qkv.weight.dtype)
        return super().features(boards, aux, sinks=sinks)


def build_attention(size, variant):
    """The fixed control always contributes exp(0) to each softmax denominator."""
    if size != "blunder" and size not in SIZES:
        raise ValueError(f"Unknown size {size!r}")
    if variant not in ("sink", "fixed_sink"):
        raise ValueError(f"Unknown attention variant {variant!r}")
    return _SinkEcho(size, variant == "sink")
