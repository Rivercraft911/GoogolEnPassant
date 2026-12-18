"""Opt into shape-batched Muon for new Rev 2 trainers, including resumed ones.

    with batched_muon():
        trainer = Trainer(...)

The trainer retains its optimizer after the context exits. Each group uses
the installed MLX Muon update, including the 2D norm and Newton-Schulz steps.
Only transient arrays gain a batch axis. No changes to the checkpoint schema.
This uses the grouping strategy from metal_backbone without importing its
Apple-specific kernel registration on CUDA.
"""
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import Lock
from types import MethodType

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_map

from gep.training import scale_core


def _apply_gradients(self, gradients, parameters):
    if not self._initialized:
        self.init(gradients)
    # Let MLX advance the schedule and step once, with no per-leaf work.
    optim.Muon.apply_gradients(self, {}, {})
    groups = defaultdict(list)
    updated = []

    def collect(g, p, state):
        if g.ndim != 2 or g.shape != p.shape or set(state) != {"v"} or state["v"].shape != g.shape:
            raise ValueError("Expected a matrix and matching Muon gradient and velocity")
        key = (g.shape, g.dtype, p.dtype, state["v"].dtype)
        groups[key].append((len(updated), g, p, state))
        updated.append(None)
        return len(updated) - 1

    indices = tree_map(collect, gradients, parameters, self.state)

    def single(g, p, v):
        # Return the new momentum explicitly so vmap sees a pure function.
        state = {"v": v}
        weight = self.apply_single(g, p, state)
        return weight, state["v"]

    for group in groups.values():
        if len(group) == 1:
            i, g, p, state = group[0]
            updated[i] = self.apply_single(g, p, state)
            continue
        ids, gs, ps, states = zip(*group)
        weights, velocity = mx.vmap(single)(mx.stack(gs), mx.stack(ps), mx.stack([s["v"] for s in states]))
        # Iteration uses a single split per stack. Indexing each matrix separately
        # emits a gather per leaf on MLX 0.32.5.
        for i, state, w, v in zip(ids, states, weights, velocity, strict=True):
            updated[i], state["v"] = w, v
    return tree_map(updated.__getitem__, indices)


_enabled = ContextVar("batched_muon", default=False)
_lock = Lock()
_users = 0


@contextmanager
def batched_muon():
    """Scope the factory hook to opted-in contexts without patching MLX."""
    global _users
    with _lock:
        if not _users:
            original = scale_core.make_optimizer

            @wraps(original)
            def make_optimizer(kind, *args, **kwargs):
                opt = original(kind, *args, **kwargs)
                if _enabled.get() and kind == "muon":
                    muon = opt.optimizers[0]
                    if type(muon) is not optim.Muon or "apply_gradients" in vars(muon):
                        raise TypeError("Expected MLX Muon for the block matrices")
                    muon.apply_gradients = MethodType(_apply_gradients, muon)
                return opt

            scale_core.make_optimizer = make_optimizer
        _users += 1
    token = _enabled.set(True)
    try:
        yield
    finally:
        _enabled.reset(token)
        with _lock:
            _users -= 1
            if not _users:
                scale_core.make_optimizer = scale_core.make_optimizer.__wrapped__
