"""Train only the new Echo 2 comparison on cached features from a frozen Echo."""

from functools import partial

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from benchmarks.models.echo2 import Echo2, _Readout, centered_features, compare_moves
from gep.models.echo import EchoModel


def from_echo(weights):
    """Load all parent tensors strictly, adding only the neutral comparison."""
    model = Echo2(centered=True)
    tensors = mx.load(str(weights))
    if "pair" in tensors:
        raise ValueError("Expected original Echo weights")
    model.load_weights([*tensors.items(), ("pair", mx.zeros_like(model.pair))], strict=True)
    model.eval()
    return model


def features(model, pieces, aux, moves, legal):
    if not model.centered or model.pool != "policy":
        raise ValueError("Expected centered Echo 2 with policy weights")
    view = _Readout(model)
    logits, _, _ = EchoModel.__call__(view, pieces, aux, moves, legal)
    return centered_features(view.hidden, legal), logits


def cache(model, train, batch=256, check=lambda: None):
    """Only the fixed judge features and original move scores are needed."""
    blocks = []
    for start in range(0, len(train[0]), batch):
        check()
        block = features(model, *(x[start:start + batch] for x in train[:4]))
        mx.eval(block)
        blocks.append(block)
    result = tuple(mx.concatenate(chunks) for chunks in zip(*blocks, strict=True))
    mx.eval(result)
    return result


def objective(pair, features, base, legal, targets):
    logits = base + compare_moves(features, base, legal, pair, "policy")
    return (mx.logsumexp(logits, axis=1) - (targets * logits).sum(axis=1)).mean()


def fit_pair(cached, legal, targets, seed, *, batch=128, rate=.003, check=lambda: None):
    """One shuffled pass with a fresh matrix and fresh optimizer on each call."""
    n = len(legal)
    if (not n or targets.shape != legal.shape or cached[1].shape != legal.shape
            or cached[0].shape != (*legal.shape, 32) or batch < 1 or rate <= 0):
        raise ValueError("Invalid comparison training inputs")
    pair = mx.zeros((16, 16))
    opt = optim.Adam(rate)
    opt.init({"pair": pair})
    gradient = mx.value_and_grad(objective)

    @partial(mx.compile, inputs=opt.state, outputs=opt.state)
    def step(matrix, ids, hidden, base, mask, policy):
        loss, grad = gradient(matrix, hidden[ids], base[ids], mask[ids], policy[ids])
        update = opt.apply_gradients({"pair": grad}, {"pair": matrix})
        return update["pair"], loss

    order = mx.array(np.random.default_rng(seed).permutation(n), mx.int32)
    losses = []
    for start in range(0, n, batch):
        if start % (16 * batch) == 0:
            check()
        pair, loss = step(pair, order[start:start + batch], *cached, legal, targets)
        losses.append(loss)
        if len(losses) % 16 == 0:
            mx.eval(pair, opt.state, losses[-16:])
    history = np.asarray(mx.stack(losses))
    if (not np.isfinite(history).all() or not mx.isfinite(pair).all().item()
            or int(opt.state["step"].item()) != len(losses)):
        raise RuntimeError("Invalid comparison update")
    return pair, history
