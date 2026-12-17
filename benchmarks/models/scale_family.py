"""Matched Echo backbones. All aliases use EchoModel's legal-move scorer.

Use build(name) for a random initialization. To compare sharing on a trained
Echo without changing its initial decisions, use build("untied", parent=echo).
Checkpoint files contain tensors only. Save the alias alongside the weights.
"""

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

from gep.models.backbone import Block, Config, Pawn
from gep.models.echo import EchoModel


@dataclass(frozen=True)
class Spec:
    dim: int
    heads: int
    hidden: int
    layers: int
    passes: int

    @property
    def depth(self):
        return self.layers * self.passes


SPECS = {
    "echo":    Spec(96,  4, 192,  4, 2),
    "once":    Spec(96,  4, 192,  4, 1),
    "repeat":  Spec(96,  4, 192,  4, 4),
    "half":    Spec(96,  4, 216,  4, 2),
    "untied":  Spec(96,  4, 192,  8, 1),
    "deep":    Spec(96,  4, 192,  9, 1),
    "wide":    Spec(144, 6, 304,  4, 2),
    "teacher": Spec(256, 8, 552, 14, 1),
}


def _normalize(block):
    for layer in (block.n1, block.n2, block.qn, block.kn):
        layer.eps = 2**-23
    return block


class ScaledEcho(EchoModel):
    """Vary board dimensions while preserving both 32-channel move queries."""

    def __init__(self, spec):
        d = spec.dim
        sizes = (d, spec.heads, spec.hidden, spec.layers, spec.passes)
        if any(type(n) is not int or n < 1 for n in sizes) or d % spec.heads or d % 4:
            raise ValueError("Invalid width, head count, hidden size or depth")
        cfg = Config(dim=d, heads=spec.heads, layers=spec.layers, gab_templates=20,
                     mlp_mult=spec.hidden / d, value_dim=4)
        Pawn.__init__(self, cfg)
        if self.blocks[0].down.weight.shape[1] != spec.hidden:
            raise ValueError("Inexact hidden width")
        self.templates = nn.Linear(16, 225)
        for block in self.blocks:
            _normalize(block)
        self.norm.eps = 2**-23
        self.passes = spec.passes
        self.rounds = 2
        self.use_slots = True
        self.v2 = nn.Linear(64 * 4, 32)
        self.v3 = nn.Linear(32, 1)
        self.query = nn.Linear(2 * d, 64)
        self.key = nn.Linear(d, 64)
        self.content = nn.Linear(d, 32)
        self.slots = mx.random.normal((4, 64)) * 0.5
        self.exchange = nn.Linear(32, 32, bias=False)
        self.judge = nn.Linear(128, 32)
        self.delta = nn.Linear(32, 1, bias=False)


def _shapes(model):
    return {name: tensor.shape for name, tensor in tree_flatten(model.parameters())}


def build(name, *, parent=None):
    """Build a registered experiment. The parent must be a standard 4×2 Echo."""
    if not isinstance(name, str) or name not in SPECS:
        raise ValueError(f"Unknown Echo configuration: {name}")
    spec = SPECS[name]
    if spec.dim != 96 or spec.hidden != 192:
        if parent is not None:
            raise ValueError("Changing width requires fresh training")
        return ScaledEcho(spec)

    # Preserve Echo's original initialization order for comparisons at width 96.
    model = EchoModel()
    if parent is not None:
        if (type(parent) is not EchoModel or parent.passes != 2 or parent.rounds != 2
                or not parent.use_slots or parent.cfg != model.cfg
                or _shapes(parent) != _shapes(model)):
            raise ValueError("Expected a standard two-pass Echo parent")
        model.update(tree_map(lambda v: mx.array(v), parent.parameters()))
    model.passes = spec.passes
    model.cfg.layers = spec.layers
    for i in range(4, spec.layers):
        layer = _normalize(Block(model.cfg))
        # Duplicate the four trained blocks into distinct modules. Any extra
        # residual block starts at identity because both outputs are zero.
        if parent is not None and i < 8:
            layer.update(tree_map(lambda v: mx.array(v), parent.blocks[i - 4].parameters()))
        model.blocks.append(layer)
    return model
