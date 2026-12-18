"""Experimental implementations of the same training step, scoped to one process."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn

from benchmarks.models.rev2 import _Echo
from benchmarks.training.split_qkv import _SplitFeatures
from gep.models.backbone import REL


class ExpandedTemplates(nn.Module):
    """Expand 225 offsets once per template instead of once per board and head."""

    def __init__(self, linear):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias

    def __call__(self, mix):
        # The same weight rows are used on every pass. Keep both gathers inside
        # the graph so that shared gradients reach the original 225 coefficients.
        weight = mx.take(self.weight, REL, axis=0)
        bias = mx.take(self.bias, REL, axis=0)
        return mx.addmm(bias, mix, weight.T)


@contextmanager
def implementation(method):
    """Apply before model creation and tracing. Never mutate disk checkpoints."""
    if method not in ("baseline", "expanded", "relative", "muon", "expanded+muon", "relative+muon"):
        raise ValueError("Unknown CUDA experiment")
    parts = method.split("+")
    with ExitStack() as stack:
        if "muon" in parts:
            from benchmarks.training.rev2_batched_muon import batched_muon
            stack.enter_context(batched_muon())
        if "expanded" in parts:
            init = _Echo.__init__

            def expanded(model, size):
                init(model, size)
                model.templates = ExpandedTemplates(model.templates)

            stack.enter_context(patch.object(_Echo, "__init__", expanded))
            stack.enter_context(patch.object(_SplitFeatures, "_relative", staticmethod(lambda x: x)))
        elif "relative" in parts:
            from benchmarks.training.rev2_cuda_relative import relative
            stack.enter_context(patch.object(_SplitFeatures, "_relative", staticmethod(relative)))
        yield
