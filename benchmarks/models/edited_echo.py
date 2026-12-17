"""Expose candidate-specific piece changes to Echo's second read.

Build sparse edits once with make_edits, then pass the three outputs as MLX
arrays after the usual pieces, aux, moves and legal inputs. All three modes
share a checkpoint format. The mode is an experiment setting, so record it
alongside each checkpoint.

Run the synthetic checks from the repository root with
`python -m unittest tests.models.test_edited_echo`.
"""

import chess
import mlx.core as mx
import mlx.nn as nn
import numpy as np

from gep.board import OWN
from gep.models.echo import EchoModel


def make_edits(pieces, moves, legal):
    """Return (square, new piece code, valid edit) arrays of shape [B, N, 4].

    Inputs follow gep.board. The caller supplies legal standard-chess moves in
    the mover's coordinates. A pawn on the last rank always becomes a queen.
    Padding may contain arbitrary move coordinates and never produces an edit.
    """
    p = np.asarray(pieces)
    m = np.asarray(moves)
    live = np.asarray(legal, dtype=np.bool_)
    if live.ndim != 2 or m.shape != (*live.shape, 2) or p.shape != (live.shape[0], 64):
        raise ValueError("Expected pieces [B,64], moves [B,N,2], legal [B,N]")
    if m.dtype.kind not in "iu" or p.dtype.kind not in "iu":
        raise TypeError("Piece codes and square indices must be integers")
    if np.any(live[..., None] & ((m < 0) | (m > 63))):
        raise ValueError("A legal move contains a square outside 0..63")
    indices = np.zeros((*live.shape, 4), dtype=np.int32)
    after = np.zeros_like(indices)
    mask = np.zeros_like(indices, dtype=np.bool_)
    rows = np.arange(live.shape[0])[:, None]
    src, dst = indices[..., 0], indices[..., 1]
    indices[..., :2] = np.where(live[..., None], m, 0)
    moving = p[rows, src]
    if np.any(live & ((moving < 1) | (moving > 6) | (src == dst))):
        raise ValueError("A legal move must start on a friendly piece and change squares")
    pawn = live & (moving == OWN["P"])
    promote = pawn & (dst >= chess.A8)
    ep = pawn & (dst // 8 == 5) & (dst % 8 != src % 8) & (p[rows, dst] == 0)
    king = live & (moving == OWN["K"]) & (src == chess.E1)
    castle = king & ((dst == chess.C1) | (dst == chess.G1))
    mask[..., :2] = live[..., None]
    after[..., 1] = np.where(live, np.where(promote, OWN["Q"], moving), 0)
    mask[..., 2] = ep | castle
    mask[..., 3] = castle
    # The captured pawn stands one rank behind the destination. Castling
    # changes two additional squares, the rook's starting and landing squares.
    rook_src = np.where(dst == chess.G1, chess.H1, chess.A1)
    indices[..., 2] = np.where(ep, dst - 8, np.where(castle, rook_src, 0))
    indices[..., 3] = np.where(castle, (src + dst) // 2, 0)
    after[..., 3] = np.where(castle, OWN["R"], 0)
    return indices, after, mask


class EditedEcho(EchoModel):
    """Use one shared 96→8→32 projection for both queries and every move.

    All modes store the same 470,166 weights. The plain control bypasses the
    extra 1,024 weights. Raw uses the original attention on changed squares.
    Normalized divides by their summed attention, with a floor of 1/64 to
    cap the multiplier. Use net.update(parent.parameters()) to initialize
    from a standard two-read Echo.
    """

    def __init__(self, mode="raw"):
        if mode not in ("plain", "raw", "normalized"):
            raise ValueError("Expected plain, raw or normalized")
        super().__init__()
        self.mode = mode
        self.down = nn.Linear(96, 8, bias=False)
        self.up = nn.Linear(8, 32, bias=False)
        self.up.weight = mx.zeros_like(self.up.weight)

    def _edit(self, pieces, attn, indices, after, mask):
        # Padded entries can contain sentinels. Sanitize them before any gather.
        indices = mx.where(mask, indices, 0)
        after = mx.where(mask, after, 0)
        # Project the 13 piece types once, then gather the sparse differences.
        table = self.down(self.piece.weight)
        before = pieces[mx.arange(pieces.shape[0])[:, None, None], indices]
        delta = table[after] - table[before]
        alpha = mx.take_along_axis(attn, indices[:, None], axis=-1)
        alpha = mx.where(mask[:, None], alpha, 0.0)
        if self.mode == "normalized":
            alpha = alpha / mx.maximum(alpha.sum(axis=-1, keepdims=True), 1.0 / 64)
        return self.up((alpha[..., None] * delta[:, None]).sum(axis=-2))

    def __call__(self, pieces, aux, moves, legal, indices, after, mask, refine=True):
        if self.mode == "plain":
            return super().__call__(pieces, aux, moves, legal, refine=refine)
        # EchoModel computes both reads together. Keep the same four slots
        # and exchange, applying the change to candidate summaries only.
        x = self.features(pieces, aux)
        b, n, _ = moves.shape
        rows = mx.arange(b)[:, None]
        endpoints = mx.where(legal[..., None], moves, 0)
        start, end = (x[rows, endpoints[..., i]] for i in (0, 1))
        direct = (self.pq(start) * self.pk(end)).sum(-1) * (32**-0.5)
        v = nn.gelu(self.v1(x)).reshape(b, -1)
        value = self.v3(nn.gelu(self.v2(v))).squeeze(-1)

        def heads(t):
            return t.reshape(b, t.shape[1], 2, 32).transpose(0, 2, 1, 3)

        keys = heads(self.key(x))
        content = mx.broadcast_to(self.content(x)[:, None], (b, 2, 64, 32))
        q = heads(self.query(mx.concatenate([start, end], axis=-1)))
        slots = mx.broadcast_to(self.slots, (b, 4, 64))
        q = mx.concatenate([q, heads(slots)], axis=2)
        attn = mx.softmax((q @ keys.transpose(0, 1, 3, 2)) * (32**-0.5), axis=-1)
        read = attn @ content
        correction = self._edit(pieces, attn[:, :, :n], indices, after, mask & legal[..., None])
        read = mx.concatenate([read[:, :, :n] + correction, read[:, :, n:]], axis=2)
        q = q + self.exchange(read[:, ::-1])
        keys = mx.concatenate([keys, q[:, :, n:]], axis=2)
        content = mx.concatenate([content, read[:, :, n:]], axis=2)
        q = q[:, :, :n]
        scores = (q @ keys.transpose(0, 1, 3, 2)) * (32**-0.5)
        if refine:
            summary = mx.softmax(scores, axis=-1) @ content
            evidence = mx.concatenate([q, summary], axis=-1)
            evidence = evidence.transpose(0, 2, 1, 3).reshape(b, n, 128)
            direct = direct + self.delta(nn.silu(self.judge(evidence))).squeeze(-1)
        reply = scores[:, :, :, :64].transpose(0, 2, 1, 3)
        return mx.where(legal, direct, -1e9), value, reply
