"""Four additions to two-pass Echo. Keep every common parameter and initial prediction."""

import mlx.core as mx
import mlx.nn as nn

from benchmarks.models.echo2 import _Readout
from benchmarks.models.rev2 import _Echo
from benchmarks.training.split_qkv import _block
from gep.models.backbone import sightlines
from gep.models.echo import EchoModel


class _BoardExperiment(_Echo):
    """Leave every spatial bias and ordinary attention operation on 64 squares."""

    def features(self, boards, aux):
        x = self.piece(boards) + self.square
        x = x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None]
        x = x.astype(self.blocks[0].qkv.weight.dtype)
        masks = sightlines(boards).astype(x.dtype)

        def bias(mix):
            return self._relative(self.templates(mix[..., :16])) + mix[..., 16:] @ masks

        return self.norm(self.encode(x, bias).astype(self.pq.weight.dtype))


class _Reinject(_BoardExperiment):
    """Let pass two recover the original piece and location in each channel."""

    def __init__(self, size):
        super().__init__(size)
        self.experiment_gate = mx.zeros((self.cfg.dim,))

    def encode(self, x, bias):
        original = x
        for block in self.blocks:
            x = _block(block, x, bias)
        x = x + mx.tanh(self.experiment_gate).astype(x.dtype) * original
        for block in self.blocks:
            x = _block(block, x, bias)
        return x


class _DepthMix(_BoardExperiment):
    """Each block can recover any earlier input besides its immediate residual."""

    def __init__(self, size):
        super().__init__(size)
        depth = len(self.blocks) * self.passes
        self.experiment_skip = mx.zeros((depth * (depth - 1) // 2,))

    def encode(self, x, bias):
        weights = self.experiment_skip.astype(x.dtype)
        history = []
        offset = 0
        for _ in range(self.passes):
            for block in self.blocks:
                state = x
                for earlier in history:
                    x = x + weights[offset] * earlier
                    offset += 1
                history.append(state)
                x = _block(block, x, bias)
        return x


def _neighbors(moves, legal):
    """Exclude self, padding and moves with neither endpoint in common."""
    src, dst = moves[..., 0], moves[..., 1]
    shared = (src[:, :, None] == src[:, None, :]) | (dst[:, :, None] == dst[:, None, :])
    # On a legal chessboard no friendly move ends on another move's source.
    index = mx.arange(moves.shape[1])
    return shared & legal[:, None, :] & legal[:, :, None] & (index[:, None] != index)


class _Endpoints(_Echo):
    """Attend to competing legal moves and score the difference in judge features."""

    def __init__(self, size):
        super().__init__(size)
        self.experiment_qk = nn.Linear(32, 16, bias=False)
        self.experiment_diff = mx.zeros((32, 32))

    def __call__(self, pieces, aux, moves, legal, refine=True, *, with_hidden=False):
        if with_hidden and not refine:
            raise ValueError("Move features require the judge")
        view = _Readout(self)
        logits, value, reply = EchoModel.__call__(view, pieces, aux, moves, legal, refine)
        if not refine:
            return logits, value, reply
        h = view.hidden
        q, k = mx.split(self.experiment_qk(h), 2, axis=-1)
        mask = _neighbors(moves, legal)
        scores = (q @ k.transpose(0, 2, 1)) * (8 ** -0.5)
        # Isolated moves have no correction, including fully padded rows.
        weights = mx.softmax(mx.where(mask, scores, -1e9), axis=-1)
        other = weights @ h
        delta = ((h @ self.experiment_diff) * (h - other)).sum(-1) * (32 ** -0.5)
        outputs = logits + mx.where(mask.any(-1), delta, 0.), value, reply
        return (*outputs, h) if with_hidden else outputs


class _Registers(_BoardExperiment):
    """Carry four extra vectors per board. At each pass they read and write all squares."""

    def __init__(self, size):
        super().__init__(size)
        self.experiment_memory = mx.random.normal((4, self.cfg.dim)) * .1
        self.experiment_write = mx.zeros((self.passes, self.cfg.dim))

    def encode(self, x, bias):
        memory = self.experiment_memory.astype(x.dtype)
        gates = mx.tanh(self.experiment_write).astype(x.dtype)
        for i in range(self.passes):
            for block in self.blocks:
                x = _block(block, x, bias)
            board = mx.fast.rms_norm(x, None, 1e-5)
            queries = mx.fast.rms_norm(memory, None, 1e-5)
            scores = (queries @ board.transpose(0, 2, 1)) * (self.cfg.dim ** -0.5)
            memory = memory + mx.softmax(scores, axis=-1) @ board
            message = mx.softmax(scores.transpose(0, 2, 1), axis=-1) @ memory
            x = x + gates[i] * message
        return x


def build_experiment(size, variant):
    return {"reinject": _Reinject, "depth_mix": _DepthMix, "endpoints": _Endpoints,
            "registers": _Registers}[variant](size)
