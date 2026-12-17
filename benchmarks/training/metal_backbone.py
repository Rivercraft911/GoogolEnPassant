"""Opt-in Apple GPU training for EchoWorkspace. Run in a fresh output directory.

Use standard fp32 EchoWorkspace for inference. Keep the ordinary model and
optimizer layout so a saved training state can be checked with Trainer.
"""
from types import MethodType
import sys

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map

from gep.models.backbone import REL
from gep.training.scale_core import Trainer
from .split_qkv import SplitEchoWorkspace

NAME = "echo-workspace-metal"

_BACK = mx.fast.metal_kernel(
    name="relative_bias_reduce", input_names=["cot"], output_names=["out"],
    source="""
    const uint tid = thread_position_in_grid.x;
    const uint b = tid / 225;
    const uint r = tid % 225;
    const int dx = int(r % 15) - 7;
    const int dy = int(r / 15) - 7;
    const int nx = 8 - metal::abs(dx), ny = 8 - metal::abs(dy);
    const int q0 = metal::max(dy,0)*8 + metal::max(dx,0);
    const int k0 = q0 - (dy*8 + dx);
    // Moving both endpoints by one file advances 64 + 1 entries.
    // One rank advances 8 times that, or 520 entries.
    const int start = 4096*b + q0*64 + k0;
    float acc = 0.;
    for (int y=0; y<ny; ++y) {
        const int i = start + y * 520;
        for (int x=0; x<nx; ++x) acc += float(cot[i + x*65]);
    }
    out[tid] = T(acc);
    """)


@mx.custom_function
def relative(learned):
    return mx.take(learned, REL, axis=-1)


@relative.vjp
def _relative_vjp(primals, cot, out):
    shape = cot.shape[:-1] + (225,)
    if cot.shape[-1] != 4096:
        raise ValueError("Expected 64 by 64 relative attention")
    n = cot.size // 4096 * 225
    return _BACK(inputs=[cot], template=[("T", cot.dtype)],
                 grid=(n, 1, 1), threadgroup=(128, 1, 1),
                 output_shapes=[shape], output_dtypes=[cot.dtype])[0]


class MetalWorkspace(SplitEchoWorkspace):
    """Pair the split encoder with a packed policy readout."""

    @staticmethod
    def _relative(learned):
        # Same lookup in the forward pass. Its gradient sums each relative
        # diagonal once in float32 without competing updates to a shared bin.
        return relative(learned)

    def __call__(self, pieces, aux, moves, legal, refine=True, move_read=True):
        x = self.features(pieces, aux)
        b, n, _ = moves.shape
        d = x.shape[-1]
        # The resulting [start, end] rows are already adjacent for the
        # query linear layer. Its backward pass uses a single scatter.
        ids = mx.where(legal[:, :, None], moves, 0)
        ids = ids + 64 * mx.arange(b)[:, None, None]
        pair = mx.take(x.reshape(b * 64, d), ids, axis=0).reshape(b, n, 2 * d)
        start, end = mx.split(pair, 2, axis=-1)
        source, target = self.pq(start), self.pk(end)
        direct = (source * target).sum(-1) * (32**-.5)

        v = nn.gelu(self.v1(x)).reshape(b, -1)
        value = self.v3(nn.gelu(self.v2(v))).squeeze(-1)

        # Only combine the small parameter matrices. Both projections now
        # share one large activation read and one backward matmul into x.
        w = mx.concatenate([self.key.weight, self.content.weight], axis=0)
        bias = mx.concatenate([self.key.bias, self.content.bias], axis=0)
        kv = mx.addmm(bias, x, w.T)
        key = kv[:, :, :64].reshape(b, 64, 2, 32).transpose(0, 2, 1, 3)
        content = mx.broadcast_to(kv[:, None, :, 64:], (b, 2, 64, 32))
        q = self.query(pair).reshape(b, n, 2, 32).transpose(0, 2, 1, 3)
        scores = (q @ key.transpose(0, 1, 3, 2)) * (32**-.5)
        if refine and move_read:
            summary = mx.softmax(scores, axis=-1) @ content
            evidence = mx.concatenate([q, summary], axis=-1)
            evidence = evidence.transpose(0, 2, 1, 3).reshape(b, n, 128)
            direct = direct + self.delta(nn.silu(self.judge(evidence))).squeeze(-1)
        if refine and self.use_slots and self.rounds:
            direct = direct + self._workspace(key, content, source, target)
        return mx.where(legal, direct, -1e9), value, scores.transpose(0, 2, 1, 3)


def _apply(self, gradients, parameters):
    # The original optimizer still owns the schedule and counter. Advancing on
    # an empty tree runs exactly those operations and no per-weight updates.
    if not self._initialized:
        self.init(gradients)
    optim.Muon.apply_gradients(self, {}, {})
    groups = {}
    output = []

    def collect(g, w, state):
        if g.ndim != 2 or set(state) != {"v"} or w.shape != g.shape:
            raise ValueError("Expected 2D Muon block matrices and velocity buffers")
        index = len(output)
        output.append(None)
        key = (g.shape, g.dtype, w.dtype, state["v"].dtype)
        groups.setdefault(key, []).append((index, g, w, state))
        return index

    slots = tree_map(collect, gradients, parameters, self.state)

    def one(g, w, v):
        # Vmap preserves per-matrix normalization, transpose and learning-rate
        # scaling, and calls the installed optimizer's actual Newton-Schulz code.
        state = {"v": v}
        updated = self.apply_single(g, w, state)
        return updated, state["v"]

    for group in groups.values():
        if len(group) == 1:
            i, g, w, state = group[0]
            output[i] = self.apply_single(g, w, state)
            continue
        indices, grads, weights, states = zip(*group)
        updated, velocity = mx.vmap(one)(
            mx.stack(grads), mx.stack(weights), mx.stack([s["v"] for s in states])
        )
        for j, (i, state) in enumerate(zip(indices, states, strict=True)):
            output[i] = updated[j]
            state["v"] = velocity[j]
    return tree_map(lambda i: output[i], slots)


def enable(trainer):
    """Enable after construction/resume, before the first compiled Trainer.step."""
    opt = trainer.opt
    if (not isinstance(opt, optim.MultiOptimizer) or len(opt.optimizers) != 2
            or type(opt.optimizers[0]) is not optim.Muon
            or type(opt.optimizers[1]) is not optim.AdamW):
        raise ValueError("Expected a Muon plus AdamW Trainer")
    muon = opt.optimizers[0]
    if "apply_gradients" in vars(muon):
        raise ValueError("This optimizer already has a local override")
    muon.apply_gradients = MethodType(_apply, muon)
    return trainer


class MetalTrainer(Trainer):
    def __init__(self, name, *args, **kwargs):
        super().__init__(name, *args, **kwargs)
        if name == NAME:
            enable(self)


def main():
    from gep.training import scale
    if mx.default_device() != mx.gpu:
        raise RuntimeError("Use an Apple GPU for the experimental Metal trainer")
    # Only this standalone process uses the new architecture and grouped Muon.
    scale.ARCH[NAME] = MetalWorkspace
    scale.Trainer = MetalTrainer
    if not any(arg == "--arms" or arg.startswith("--arms=") for arg in sys.argv[1:]):
        sys.argv.extend(["--arms", NAME])
    scale.main()


if __name__ == "__main__":
    main()
