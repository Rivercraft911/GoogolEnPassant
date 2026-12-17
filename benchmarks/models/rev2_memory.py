"""Give each square a lookup for the pieces facing it on four pairs of rays.

Inspired by deterministic lookup in Engram (https://arxiv.org/abs/2601.07372).
The piece alphabet permits exact indexing without hashing.
"""

import mlx.core as mx

from benchmarks.models.rev2 import _Echo
from benchmarks.models.widen import SIZES
from benchmarks.training.split_qkv import _block
from gep.models.backbone import sightlines


def _directions():
    # sightlines already excludes unaligned squares. Only direction remains.
    squares = mx.arange(64)
    file, rank = squares % 8, squares // 8
    dx = mx.sign(file[None, :] - file[:, None])
    dy = mx.sign(rank[None, :] - rank[:, None])
    steps = dict(W=(-1, 0), E=(1, 0), S=(0, -1), N=(0, 1),
                 SW=(-1, -1), NE=(1, 1), SE=(1, -1), NW=(-1, 1))
    masks = {name: (dx == x) & (dy == y) for name, (x, y) in steps.items()}
    orders = {"memory": "W E S N SW NE SE NW", "corner": "W N S E SW NW SE NE"}
    return {key: mx.stack([masks[d] for d in order.split()], -1).astype(mx.float32)
            for key, order in orders.items()}


_DIRECTIONS = _directions()
_OFFSET = mx.array([0, 0, 144, 144])


def _lookup(boards, masks, table, variant):
    """Reuse the two clear-line masks. Only the first occupied square contributes."""
    clear = (masks[:, 0] + masks[:, 1]).reshape(-1, 64, 64)
    visible = clear * boards[:, None, :]
    # One small matrix product per square, with the batch as its rows.
    rays = visible.swapaxes(0, 1) @ _DIRECTIONS[variant]
    pairs = rays.swapaxes(0, 1).reshape(-1, 64, 4, 2).astype(mx.int32)
    u, v = pairs[..., 0], pairs[..., 1]
    valid = (u != 0) & (v != 0)
    index = mx.where(valid, _OFFSET + (u - 1) * 12 + (v - 1), 0)
    return mx.where(valid[..., None], table[index], 0.).reshape(-1, 64, 8)


class _Memory(_Echo):
    def __init__(self, size, variant):
        super().__init__(size)
        self.variant = variant
        self.experiment_pairs = mx.zeros((2 * 12 * 12, 2))

    def features(self, boards, aux):
        x = self.piece(boards) + self.square
        x = x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None]
        masks = sightlines(boards)
        pairs = _lookup(boards, masks, self.experiment_pairs, self.variant)
        x = x + mx.pad(pairs, [(0, 0), (0, 0), (0, self.cfg.dim - 8)])
        x = x.astype(self.blocks[0].qkv.weight.dtype)
        masks = masks.astype(x.dtype)

        def bias(mix):
            learned = self.templates(mix[..., :16])
            return self._relative(learned) + mix[..., 16:] @ masks

        for _ in range(self.passes):
            for block in self.blocks:
                x = _block(block, x, bias)
        return self.norm(x.astype(self.pq.weight.dtype))


def build_memory(size, variant):
    """Both arrangements share Echo's initialization and a zeroed 576-weight table."""
    if size != "blunder" and size not in SIZES:
        raise ValueError(f"Unknown size {size!r}")
    if variant not in _DIRECTIONS:
        raise ValueError(f"Unknown memory variant {variant!r}")
    return _Memory(size, variant)
