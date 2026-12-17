"""Recurrent Reply models with Compact's four shared transformer blocks."""

import mlx.core as mx

from .backbone import ReplyModel


class CompactReplyControl(ReplyModel):
    """Apply four full-width blocks twice. Set passes to 1 for a single sweep."""

    def __init__(self, passes=2):
        if type(passes) is not int or passes < 1:
            raise ValueError("Expected a positive integer number of passes")
        super().__init__()
        self.blocks = self.blocks[:4]
        self.cfg.layers = len(self.blocks)
        self.passes = passes


class CompactReply(CompactReplyControl):
    """Keep the complete Reply head and narrow each SwiGLU to 172 channels."""

    def __init__(self, passes=2):
        super().__init__(passes)
        hidden = 172
        self.cfg.mlp_mult = hidden / self.cfg.dim
        for block in self.blocks:
            # Match the control's initialization at the same seed. Keep paired
            # gate/content rows and the corresponding zero-initialized columns.
            gate, content = mx.split(block.up.weight, 2, axis=0)
            block.up.weight = mx.concatenate([gate[:hidden], content[:hidden]], axis=0)
            block.down.weight = mx.zeros((self.cfg.dim, hidden), dtype=block.down.weight.dtype)
