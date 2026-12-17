"""Fit independent Duel readouts in parallel on the same frozen student.

Every point in the grid gets its own 512 weights and Adam moments for each
readout. The board and top-two features are shared. Training batches follow
the caller's fixed order. Use only training boards for fit().
"""
from itertools import product
import math

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from gep.models.duel import Duel, FlatDuel

GRID = tuple(product((0., .25, .5, .75, 1.), (0., .05, .25)))
ROUTES = ("flat", "latent")


class Margins(nn.Module):
    """Two routes × hyperparameters × 256 channels, without cross-trial reductions."""

    def __init__(self, count):
        super().__init__()
        self.gate = mx.ones((2, count, 256))
        self.score = mx.zeros((2, count, 256))

    def __call__(self, features):
        left = features[:, None, :, 0, :]
        right = features[:, None, :, 1, :]
        gate = 2 * mx.sigmoid(self.gate[:, :, None, :] * .5 * (left + right))
        return ((left - right) * gate * self.score[:, :, None, :]).sum(-1)

    def export(self, base, route, index):
        player = (FlatDuel if route == "flat" else Duel).from_workspace(base)
        r = ROUTES.index(route)
        player.duel.gate = self.gate[r, index]
        player.duel.score = self.score[r, index]
        return player


def extract(net, z, moves, legal):
    logits, _, context = net.policy_context(z, moves, legal)
    pair = mx.argsort(-logits, axis=1)[:, :2].astype(mx.int32)
    top = mx.take_along_axis(logits, pair, axis=1)
    features = mx.stack([net._contrast(context, pair, latent) for latent in (False, True)])
    return features, pair, top[:, 0] - top[:, 1], logits


def objective(head, features, gap, weights, penalties):
    correction = head(features)
    margin = gap + correction
    loss = (weights[None, :, :, 0] * mx.logaddexp(0., -margin)
            + weights[None, :, :, 1] * mx.logaddexp(0., margin)
            + penalties * mx.square(correction)).mean(-1)
    # Sum, not mean, so adding a trial leaves every other gradient unchanged.
    return loss.sum(), loss


def clip(grads):
    norm = mx.sqrt(sum(mx.sum(g * g, axis=-1, keepdims=True) for g in grads.values()))
    factor = mx.minimum(1. / (norm + 1e-6), 1.)
    return {k: g * factor for k, g in grads.items()}


def fit(net, inputs, policy, teacher, grid=GRID, *, batch=128, compiled=True, encoded=False):
    """Fit both readouts. inputs are (squares or frozen features, aux, moves, legal)."""
    rows = len(policy)
    if not grid or any(not 0 <= mix <= 1 or not math.isfinite(p) or p < 0 for mix, p in grid):
        raise ValueError("Expected teacher fractions in [0, 1] and finite nonnegative penalties")
    if len(inputs) != 4 or any(len(x) != rows for x in (*inputs, teacher)):
        raise ValueError("Misaligned training rows")
    if batch < 1 or rows < 2 * batch or rows % batch:
        raise ValueError("Expected at least two complete batches")
    if policy.shape != teacher.shape or policy.shape != inputs[3].shape or policy.shape[1] < 2:
        raise ValueError("Expected policy and teacher probabilities over the same move list")
    head = Margins(len(grid))
    mix = mx.array([v[0] for v in grid], mx.float32)[:, None, None]
    penalties = mx.array([v[1] for v in grid], mx.float32)[None, :, None]
    opt = optim.Adam(learning_rate=optim.cosine_decay(.003, rows // batch, end=.0003))
    opt.init(head.trainable_parameters())
    state = [head.state, opt.state]
    mx.eval(state)
    grad = nn.value_and_grad(head, objective)

    def update(x, aux, moves, legal, p, t):
        z = x if encoded else net.features(x, aux)
        features, pair, gap, _ = extract(net, z, moves, legal)
        original = mx.take_along_axis(p, pair, axis=1)
        taught = mx.take_along_axis(t, pair, axis=1)
        weights = (1. - mix) * original + mix * taught
        (_, loss), grads = grad(head, features, gap, weights, penalties)
        opt.update(head, clip(grads))
        ok = mx.take_along_axis(legal, pair, axis=1).all()
        for target in (p, t):
            ok = ok & (target >= 0).all() & (mx.abs(target.sum(-1) - 1.) < 1e-4).all()
            ok = ok & (mx.where(legal, 0., target) == 0.).all()
        return mx.where(ok, loss, float("nan"))

    if compiled:
        update = mx.compile(update, inputs=state, outputs=state)
    pending, blocks = [], []
    for i in range(0, rows, batch):
        sl = slice(i, i + batch)
        loss = update(*(column[sl] for column in inputs), policy[sl], teacher[sl])
        pending.append(loss)
        mx.async_eval(loss, state)
        if len(pending) == 16 or i + batch == rows:
            values = np.asarray(mx.stack(pending))
            if not np.isfinite(values).all():
                raise ValueError("Invalid target, illegal pair or nonfinite update")
            blocks.append(values)
            pending.clear()
    mx.eval(state)
    if int(opt.state["step"].item()) != rows // batch:
        raise RuntimeError("Incorrect number of updates")
    if not all(np.isfinite(np.asarray(v)).all() for v in head.parameters().values()):
        raise FloatingPointError("Nonfinite pair weights")
    return head, np.concatenate(blocks)


def predict_choices(net, heads, inputs, *, batch=128, compiled=True):
    """Share one board pass across the frozen reference and all trained trial heads."""
    if batch < 1 or len(inputs) != 4 or inputs[-1].shape[-1] < 2:
        raise ValueError("Expected a positive batch and at least two padded move slots")

    def forward(x, aux, moves, legal):
        features, pair, _, logits = extract(net, net.features(x, aux), moves, legal)
        delta = heads(features)
        top = mx.take_along_axis(logits, pair, axis=-1)
        valid = mx.take_along_axis(legal, pair, axis=-1).all(axis=1)
        reference = logits.argmax(axis=1)
        left = top[:, 0] + .5 * delta
        right = top[:, 1] - .5 * delta
        # The higher of the adjusted pair cannot fall below the old runner-up.
        # Keep the original argmax when the adjustment is zero, including ties.
        chosen = mx.where(left == right, mx.minimum(pair[:, 0], pair[:, 1]),
                          mx.where(left > right, pair[:, 0], pair[:, 1]))
        return reference, mx.where(valid & (delta != 0), chosen, reference), mx.isfinite(delta).all()

    if compiled:
        forward = mx.compile(forward)
    plain, choices = [], []
    for i in range(0, len(inputs[0]), batch):
        cols = [column[i:i + batch] for column in inputs]
        base, result, finite = forward(*cols)
        mx.eval(base, result, finite)
        valid = np.asarray(cols[-1])
        if not finite.item() or not valid[np.arange(len(valid)), np.asarray(result)].all():
            raise ValueError("Invalid margin or illegal decision")
        plain.append(np.asarray(base))
        choices.append(np.asarray(result))
    return np.concatenate(plain), np.concatenate(choices, axis=-1)


def main(argv=None):
    import argparse
    from pathlib import Path
    from gep.evaluation.evaluate import predict
    from gep.play import load_player
    from gep.training.core import digest, save_json
    from .recall_trial import sample

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Frozen distilled EchoWorkspace")
    parser.add_argument("--teacher", type=Path, required=True, help="Pawn teacher checkpoint")
    parser.add_argument("--shard", type=Path, required=True, help="One 500k training shard")
    parser.add_argument("--out", type=Path, required=True, help="New directory on the data drive")
    parser.add_argument("--smoke", action="store_true", help="16 training rows, two CPU updates")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Choose a fresh output directory")
    mx.set_default_device(mx.cpu if args.smoke else mx.gpu)
    rows, batch, skip = (16, 8, 0) if args.smoke else (65536, 128, 16384)
    hashes = {k: digest(getattr(args, k)) for k in ("base", "teacher", "shard")}
    net = Duel.from_workspace(args.base)
    net.eval()
    oracle = load_player(args.teacher, arch="pawn")
    inputs, policy, _ = sample(args.shard, rows, args.smoke, seed=171201, skip=skip)
    logits = oracle(*inputs)[0] if args.smoke else predict(oracle, inputs, batch=256)[0]
    teacher = mx.softmax(logits, axis=1)
    order = mx.array(np.random.default_rng(171212).permutation(rows), dtype=mx.int32)
    data = [col[order] for col in inputs]
    heads, losses = fit(net, data, policy[order], teacher[order], batch=batch, compiled=not args.smoke)
    args.out.mkdir(parents=True)
    output = args.out / "heads.safetensors"
    mx.save_safetensors(str(output), dict(heads.parameters()))
    save_json(args.out / "sweep.json", dict(
        inputs=hashes, trials=len(GRID) * len(ROUTES), routes=ROUTES, grid=GRID, batch=batch,
        rows=rows, sha256=digest(output), last_loss=losses[-1].tolist(),
        columns=["teacher_fraction", "margin_penalty"], selection_seed=171201, order_seed=171212,
        skip=skip, smoke=args.smoke))


if __name__ == "__main__":
    main()
