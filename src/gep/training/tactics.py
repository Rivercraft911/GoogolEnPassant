"""Train the two-round supervised branch with a frozen ordinary player."""
import argparse
import json
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from ..models.latent import DualHead, policy_from_features
from .core import digest, inputs, load_base, save_json, schedule


def weighted_bce(z, target, legal, factor):
    t = target.astype(mx.float32)
    weights = legal * (1. + (factor - 1.) * t)
    loss = nn.losses.binary_cross_entropy(z, t, reduction="none")
    return (loss * weights).sum() / weights.sum()


def objective(head, features, squares, moves, legal, win, bad, check):
    attack, danger, forcing = head.from_features(features, squares, moves, legal)
    return (weighted_bce(attack, win, legal, 25.)
            + weighted_bce(danger, bad, legal, 5.)
            + .35 * weighted_bce(forcing, check, legal, 3.))


def adjust(policy, attack, danger, threshold):
    # Predict both consequences for every legal choice. Check is an auxiliary label.
    risk = mx.take_along_axis(danger, policy.argmax(-1, keepdims=True), axis=1)
    penalty = mx.where(risk >= threshold, mx.clip(danger - threshold + 2., 0., 5.), 0.)
    bonus = mx.where(attack >= threshold, mx.clip(attack - threshold + 3., 0., 8.), 0.)
    return policy + bonus - penalty


class TacticalPlayer(nn.Module):
    def __init__(self, base, head, threshold):
        super().__init__()
        self.base, self.head = base, head
        self.threshold = float(threshold)

    def __call__(self, x, a, moves, legal):
        features = self.base.features(x, a)
        policy, value, reply = policy_from_features(self.base, features, moves, legal)
        attack, danger, _ = self.head.from_features(features, x, moves, legal)
        return adjust(policy, attack, danger, self.threshold), value, reply


def make_order(seed, win, use, batch=128):
    """Three quarters ordinary draws, one eighth of each rare task."""
    rng = np.random.default_rng(seed)
    rows = len(win) // batch * batch
    mixed, mates = np.flatnonzero(use), np.flatnonzero(win.any(1))
    if not rows or not len(mixed) or not len(mates):
        raise ValueError("Need mixed defenses, immediate mates and at least one batch")
    order = np.concatenate([rng.permutation(len(win))[:3 * rows // 4],
                            rng.choice(mixed, rows // 8), rng.choice(mates, rows // 8)])
    rng.shuffle(order)
    return order.astype(np.int32).reshape(-1, batch)


def read_labels(data, labels, legal):
    """Check that each tactical target aligns with a legal candidate."""
    with np.load(labels, allow_pickle=False) as d:
        if "source_sha256" in d:
            if d["source_sha256"].item() != digest(data):
                raise ValueError("Tactical labels belong to another data archive")
        else:
            # Original v4 archives recorded both hashes in an adjacent manifest.
            manifest = Path(labels).with_suffix(".json")
            if manifest.exists():
                hashes = json.loads(manifest.read_text())
                if hashes.get("source_sha256", hashes.get("source")) != digest(data):
                    raise ValueError("Legacy labels belong to another data archive")
                if hashes.get("labels", hashes.get("sha256")) != digest(labels):
                    raise ValueError("Legacy labels differ from the recorded archive")
        win, bad, check, use = [d[k] for k in ("win", "bad", "check", "use")]
    if (any(m.dtype != np.bool_ or m.shape != legal.shape for m in (win, bad, check))
            or use.dtype != np.bool_ or use.shape != (len(legal),)):
        raise ValueError("Expected boolean tactical labels matching the board dimensions")
    mixed = bad.any(1) & (bad.sum(1) < legal.sum(1))
    if ((win & bad).any() or (win & ~check).any() or ((win | bad | check) & ~legal).any()
            or not np.array_equal(use, mixed)):
        raise ValueError("Inconsistent tactical labels")
    return win, bad, check, use


def fit(base, data, labels, seed, output):
    mx.random.seed(seed)
    head = DualHead(rounds=2)
    base.freeze()
    x, a, moves, legal = inputs(data)
    win, bad, check, use = read_labels(data, labels, np.asarray(legal))
    order = make_order(seed, win, use)
    blocks = []

    @mx.compile
    def embed(p, aux):
        return base.features(p, aux).astype(mx.float16)

    for j in range(0, len(x), 512):
        block = embed(x[j:j+512], a[j:j+512])
        mx.eval(block)
        blocks.append(block)
    tensors = [mx.concatenate(blocks), x, moves, legal, mx.array(win), mx.array(bad), mx.array(check)]
    mx.eval(tensors)
    del blocks
    mx.clear_cache()
    opt = optim.AdamW(learning_rate=schedule(len(order), .0015, 80), weight_decay=.01)
    opt.init(head.trainable_parameters())
    state = [head.state, opt.state]
    mx.eval(state)
    calc = nn.value_and_grad(head, objective)

    @partial(mx.compile, inputs=state, outputs=state)
    def step(*batch):
        loss, grad = calc(head, *batch)
        grad, norm = optim.clip_grad_norm(grad, 1.)
        opt.update(head, grad)
        return mx.stack([loss, norm])

    trace = []
    for j, row in enumerate(order, 1):
        ids = mx.array(row)
        metrics = step(*[t[ids] for t in tensors])
        mx.eval(state, metrics)
        loss, norm = metrics.tolist()
        if not np.isfinite([loss, norm]).all():
            raise FloatingPointError(f"Non-finite loss at update {j}")
        if j in {1, 16, len(order)} or j % 256 == 0:
            trace.append(dict(step=j, loss=loss, grad=norm))
            print(seed, trace[-1], flush=True)
    head.save_weights(str(output))
    return dict(seed=seed, updates=len(order), trace=trace, sha256=digest(output),
                rows=int(order.size), unique=int(len(np.unique(order))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "labels", "base", "out"):
        p.add_argument("--" + field, required=True, type=Path)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / f"dual-{args.seed}.safetensors"
    if path.exists():
        p.error("Use a fresh output directory or seed")
    info = fit(load_base(args.base), args.data, args.labels, args.seed, path)
    info.update(data=digest(args.data), labels=digest(args.labels), base=digest(args.base))
    save_json(path.with_suffix(".json"), info)


if __name__ == "__main__":
    main()
