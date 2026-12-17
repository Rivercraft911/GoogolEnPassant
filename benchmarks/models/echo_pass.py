"""Echo with independent, per-channel pre-norm offsets on its second board pass."""

import mlx.core as mx
from mlx.utils import tree_map

from gep.models.echo import EchoModel
from gep.models.backbone import Block, REL, sightlines


class _SecondPass:
    """Call the existing block with two adjusted norms, without mutating its state."""

    def __init__(self, block):
        self.block = block

    def __getattr__(self, name):
        return getattr(self.block, name)

    @staticmethod
    def _affine(y, gain, bias):
        # Add the residual last. Rounding 1 + gain to BF16 can erase small gains.
        return y + (y * gain.astype(y.dtype) + bias.astype(y.dtype))

    def n1(self, x):
        b = self.block
        return self._affine(b.n1(x), b.pass2_attn_gain, b.pass2_attn_bias)

    def n2(self, x):
        b = self.block
        return self._affine(b.n2(x), b.pass2_mlp_gain, b.pass2_mlp_bias)

    def __call__(self, x, templates):
        return Block.__call__(self, x, templates)


class PassEcho(EchoModel):
    """Share all four Echo blocks and specialize only their second traversal.

    The 16 new vectors add 1,536 parameters for a total of 470,678. They
    live under blocks for BF16 compute and remain 1-D for AdamW under Muon.
    The inherited Echo move scorer, reply maps and value head are unchanged.
    """

    def __init__(self, rounds=2, use_slots=True):
        super().__init__(rounds=rounds, use_slots=use_slots)
        for block in self.blocks:
            block.pass2_attn_gain = mx.zeros((self.cfg.dim,))
            block.pass2_attn_bias = mx.zeros((self.cfg.dim,))
            block.pass2_mlp_gain = mx.zeros((self.cfg.dim,))
            block.pass2_mlp_bias = mx.zeros((self.cfg.dim,))

    @classmethod
    def from_echo(cls, model):
        """Copy a two-pass EchoModel, initially preserving its predictions."""
        if type(model) is not EchoModel or model.passes != 2:
            raise ValueError("Expected a standard two-pass EchoModel")
        result = cls(rounds=model.rounds, use_slots=model.use_slots)
        result.update(tree_map(mx.array, model.parameters()))
        result.train(model.training)
        return result

    def features(self, boards, aux):
        x = self.piece(boards) + self.square
        x = x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None]
        x = x.astype(self.blocks[0].qkv.weight.dtype)
        masks = sightlines(boards).astype(x.dtype)

        def bias(mix):
            learned = self.templates(mix[..., :16])
            return mx.take(learned, REL, axis=-1) + mix[..., 16:] @ masks

        for step in range(self.passes):
            for block in self.blocks:
                run = _SecondPass(block) if step == 1 else block
                x = run(x, bias)
        return self.norm(x.astype(self.pq.weight.dtype))
