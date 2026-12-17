"""Run a separate scale experiment with split attention projections.

Run with python -m benchmarks.training.split_qkv --data DATA --out NEW_RUN
--through-shard 1 --arms echo-workspace-split echo-workspace
"""
import sys

import mlx.core as mx
import mlx.nn as nn

from gep.models.compact_reply import CompactReply
from gep.models.echo import EchoModel
from gep.models.echo_workspace import EchoWorkspace
from gep.models.backbone import REL, sightlines


def _block(block, x, bias, *, sinks=None):
    batch, tokens, width = x.shape
    channels = width // block.h
    y = block.n1(x)
    # MLX can differentiate this split with one concatenation. Indexing the
    # transposed tensor three times introduces three scatter sums per block.
    projected = block.qkv(y).reshape(batch, tokens, 3, block.h, channels)
    q, k, v = (part.squeeze(2).transpose(0, 2, 1, 3)
               for part in mx.split(projected, 3, axis=2))
    q, k = block.qn(q), block.kn(k)
    mask = block.gab(y, bias) if block.gab is not None else None
    options = {} if sinks is None else {"sinks": sinks}
    a = mx.fast.scaled_dot_product_attention(q, k, v, scale=channels ** -0.5, mask=mask, **options)
    x = x + block.proj(a.transpose(0, 2, 1, 3).reshape(batch, tokens, width))
    gate, up = mx.split(block.up(block.n2(x)), 2, axis=-1)
    return x + block.down(nn.silu(gate) * up)


class _SplitFeatures:
    """Use the same modules, parameter paths, bias bank and number of passes."""

    @staticmethod
    def _relative(learned):
        return mx.take(learned, REL, axis=-1)

    def features(self, boards, aux, *, sinks=None):
        x = self.piece(boards) + self.square
        x = x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None]
        x = x.astype(self.blocks[0].qkv.weight.dtype)
        masks = sightlines(boards).astype(x.dtype)

        def bias(mix):
            learned = self.templates(mix[..., :16])
            return self._relative(learned) + mix[..., 16:] @ masks

        for _ in range(self.passes):
            for i, block in enumerate(self.blocks):
                x = _block(block, x, bias, sinks=None if sinks is None else sinks[i])
        return self.norm(x.astype(self.pq.weight.dtype))


class SplitEchoWorkspace(_SplitFeatures, EchoWorkspace):
    pass


class SplitEcho(_SplitFeatures, EchoModel):
    pass


class SplitCompactReply(_SplitFeatures, CompactReply):
    pass


PLAYERS = {"echo-workspace-split": SplitEchoWorkspace, "echo-split": SplitEcho,
           "compact-reply-split": SplitCompactReply}


def main():
    from gep.training import scale
    # Restrict registration to this CLI process. A distinct architecture name
    # prevents the normal scale runner from silently resuming a split job.
    scale.ARCH.update(PLAYERS)
    if not any(arg == "--arms" or arg.startswith("--arms=") for arg in sys.argv[1:]):
        sys.argv.extend(["--arms", "echo-workspace-split"])
    scale.main()


if __name__ == "__main__":
    main()
