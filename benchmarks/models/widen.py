"""Widen the four-block experiments without changing inference depth.

For staged training construct "once" for the prefix, then restore the full
optimizer checkpoint into "staged". Its final model is identical to "echo".
"""

import math

import mlx.core as mx

from benchmarks.models.hinge import HingeEcho
from benchmarks.models.scale_family import SPECS, ScaledEcho, Spec
from benchmarks.models.stream_echo import StreamEcho


SIZES = {
    "book": SPECS["wide"],
    "holyhell": Spec(480, 20, 1024, 4, 2),
}
NAMES = ("once", "echo", "staged", "hinge", "streams")


class _WideHinge(ScaledEcho):
    """Reuse the small model's six calls with a gate for each widened channel."""

    features = HingeEcho.features

    def __init__(self, spec):
        super().__init__(spec)
        self.passes = 1
        self.revisit = mx.zeros((self.cfg.dim,))


class _WideStreams(ScaledEcho):
    """The signed trace has the same seven reads at both widths."""

    features = StreamEcho.features

    def __init__(self, spec):
        super().__init__(spec)
        self.read_mix = mx.zeros(7)
        self.keep_mix = mx.full((6,), math.atanh(0.75))
        self.write_mix = mx.array([(-1)**i * math.atanh(0.5) for i in range(7)])


def make_large(name: str, size: str) -> ScaledEcho:
    """Use the same seed for identical common weights within a size."""
    if not isinstance(name, str) or name not in NAMES:
        raise ValueError(f"Unknown architecture {name!r}")
    if not isinstance(size, str) or size not in SIZES:
        raise ValueError(f"Unknown size {size!r}")
    spec = SIZES[size]
    if name == "hinge":
        return _WideHinge(spec)
    if name == "streams":
        return _WideStreams(spec)
    model = ScaledEcho(spec)
    if name == "once":
        model.passes = 1
    return model
