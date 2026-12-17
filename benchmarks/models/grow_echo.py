"""Initialize a 9,440,942-parameter player from the standard 469,142-parameter Echo.

Reload the expanded weights into ScaledEcho(SPEC). Use the same architecture
from scratch as the control when measuring the benefit of a warm start.
"""

import mlx.core as mx
from mlx.utils import tree_flatten

from gep.models.backbone import Config, count_params
from gep.models.echo import EchoModel

from .scale_family import ScaledEcho, Spec


SPEC = Spec(288, 12, 576, 11, 1)


def _repeat_rows(weight, group):
    """Keep the coordinates within each head or template bank together."""
    n = weight.shape[0]
    groups = weight.reshape(n // group, group, *weight.shape[1:])
    return mx.repeat(groups, 3, axis=0).reshape(3 * n, *weight.shape[1:])


def _expand(weight, mix):
    """Triple each 24-channel group on both sides of a linear map."""
    n, d = weight.shape
    groups = weight.reshape(n // 24, 1, 24, d // 24, 1, 24)
    return (groups * mix[None, :, None, None, :, None]).reshape(3 * n, 3 * d)


def _readout(weight, gain):
    """Collapse three copies of each input group into the original output."""
    n, d = weight.shape
    groups = weight.reshape(n, d // 24, 1, 24)
    return (groups * gain[None, None, :, None]).reshape(n, 3 * d)


def grow(parent: EchoModel) -> ScaledEcho:
    """Unroll both passes, triple the width and append three identity blocks.

    Each 24-channel head gets three adjacent copies. This preserves the four
    pooling groups in the board-conditioned attention bias. Expand in FP32
    before rounding for training. Scores can differ by floating-point error.
    """
    expected = Config(layers=4, gab_templates=20, value_dim=4)
    if (type(parent) is not EchoModel or parent.cfg != expected or parent.passes != 2
            or parent.rounds != 2 or not parent.use_slots or len(parent.blocks) != 4
            or count_params(parent) != 469142):
        raise ValueError("Expected a standard two-pass Echo parent")
    source = dict(tree_flatten(parent.parameters()))
    if any(w.dtype != mx.float32 for w in source.values()):
        raise ValueError("Expand from FP32 master weights")

    # Each row sums to one, so all three copies initially compute the same
    # activation. Unequal column sums give them distinct backward signals.
    gain = mx.array([0.5, 0.3125, 0.1875])
    mix = 0.5 * (mx.eye(3) + gain[None])

    model = ScaledEcho(SPEC)
    items = []
    for name, ref in tree_flatten(model.parameters()):
        if name.startswith("blocks."):
            _, index, leaf = name.split(".", 2)
            if int(index) >= 8:
                # Both residual projections start at zero in a fresh block.
                items.append((name, ref))
                continue
            w = source[f"blocks.{int(index) % 4}.{leaf}"]
            if leaf in ("n1.weight", "n2.weight"):
                w = _repeat_rows(w, 24)
            elif leaf in ("qkv.weight", "proj.weight", "up.weight", "down.weight"):
                w = _expand(w, mix)
            elif leaf in ("gab.mix.weight", "gab.mix.bias"):
                w = _repeat_rows(w, 20)
        else:
            w = source[name]
            if name in ("piece.weight", "square", "castle.weight", "ep.weight"):
                w = _repeat_rows(w.T, 24).T
            elif name == "norm.weight":
                w = _repeat_rows(w, 24)
            elif name in ("pq.weight", "pk.weight", "v1.weight", "query.weight",
                          "key.weight", "content.weight"):
                w = _readout(w, gain)
        if w.shape != ref.shape:
            raise ValueError(f"Expanded {name} has shape {w.shape}, expected {ref.shape}")
        items.append((name, mx.array(w)))
    model.load_weights(items, strict=True)
    mx.eval(model.parameters())
    return model
