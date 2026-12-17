"""Shared full-precision updates for consequence experiments on the released Blunder."""
from functools import partial
from time import monotonic

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from benchmarks.models.rev2 import build


FIELDS = ("x", "aux", "m", "legal")


def clone(path):
    net = build("blunder", "echo")
    net.load_weights(str(path), strict=True)
    net.eval()
    return net


def predict(net, data, batch=64, check=lambda: None):
    chunks = []
    for i in range(0, len(data["x"]), batch):
        check()
        args = [mx.array(data[k][i:i+batch]) for k in FIELDS]
        chunks.append(np.asarray(net(*args)[0]))
    logits = np.concatenate(chunks)
    if not np.isfinite(logits).all() or not (logits[~data["legal"]] < -1e7).all():
        raise ValueError("Nonfinite or unmasked policy")
    return logits


def update(net, data, extra, objective, order, *, batch, rate, check):
    """One shuffled epoch. The objective returns the total and two loss components."""
    if (batch < 1 or not 0 < rate < 1 or len(order) == 0
            or not np.array_equal(np.sort(order), np.arange(len(data["x"])))):
        raise ValueError("Expected a valid schedule and permutation of every training row")
    net.train()
    optimizer = optim.Adam(learning_rate=rate)
    optimizer.init(net.trainable_parameters())
    state = [net.state, optimizer.state]

    grad = nn.value_and_grad(net, objective)

    @partial(mx.compile, inputs=state, outputs=state)
    def step(*args):
        (_, metrics), grads = grad(net, *args)
        optimizer.update(net, grads)
        return metrics

    start = monotonic()
    totals = np.zeros(2)
    fields = [data[k] for k in FIELDS] + extra
    for i in range(0, len(order), batch):
        check()
        ids = order[i:i+batch]
        metrics = step(*(mx.array(a[ids]) for a in fields))
        mx.eval(metrics, state)
        totals += len(ids) * np.asarray(metrics)
        if not np.isfinite(totals).all():
            raise FloatingPointError("Nonfinite consequence objective")
    net.eval()
    steps = int(optimizer.state["step"].item())
    if steps != (len(order) + batch - 1) // batch:
        raise RuntimeError("Incorrect update count")
    return dict(train_s=monotonic() - start, steps=steps, mean_losses=(totals / len(order)).tolist())
