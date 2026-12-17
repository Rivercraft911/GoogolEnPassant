"""Warm-start three matched Echo 3 students on complete self-play games."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
from time import monotonic

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from benchmarks.data.game_split import disjoint_rows, shuffled_outcomes, split
from benchmarks.data.trajectories import pack
from benchmarks.evaluation.family_eval import load_checkpoint
from benchmarks.models.echo3 import Echo3
from benchmarks.selfplay.echo3 import FEATURES
from benchmarks.training.outcome_loss import loss, prior_probs, validate
from gep.models.backbone import count_params
from gep.training.core import digest, save_json


ARMS = ("recurrent", "reset", "shuffled")
FIELDS = (*FEATURES, "action", "outcome", "prior")


def load_student(path):
    """The same weights allow two recurrence settings. Require the matching record."""
    path = Path(path)
    info = json.loads(path.with_suffix(".json").read_text())
    if (info["arm"] not in ARMS or info["inference"] != "echo3"
            or info["recurrent"] is not (info["arm"] != "reset")
            or digest(path) != info["weights_sha256"]):
        raise ValueError("Invalid Echo 3 checkpoint record")
    net = Echo3(recurrent=info["recurrent"])
    if count_params(net) != info["params"]:
        raise ValueError("Parameter count mismatch")
    net.load_weights(str(path), strict=True)
    net.eval()
    return net, info


def prepare(play, parent_info, holdout, seed):
    manifest = json.loads((play / "manifest.json").read_text())
    path = play / "games.json"
    if manifest["parent"] != parent_info or digest(path) != manifest["games_sha256"]:
        raise ValueError("Replay parent or game hash mismatch")
    games = json.loads(path.read_text())
    finished = [g for g in games if g["result"] != "*"]
    if len(games) != manifest["sampled_games"]:
        raise ValueError("Unexpected number of games")
    train_games, dev_games, report = split(finished, holdout=holdout, seed=seed)
    train, dev = pack(train_games), pack(dev_games)
    keep = disjoint_rows(train, dev)
    if not keep.any():
        raise ValueError("All development positions were in training")
    dev = {k: a[keep] for k, a in dev.items()}
    report.update(games_sha256=manifest["games_sha256"], skipped_games=len(games)-len(finished),
                  excluded_dev_rows=int((~keep).sum()))
    return train, dev, report


def counts(data):
    return dict(decisions=len(data["x"]), games=len(np.unique(data["game"])),
                outcomes=np.bincount(data["outcome"], minlength=3).tolist(),
                late=int((np.count_nonzero(data["x"], axis=1) <= 12).sum()),
                promotion_available=int((data["m"][..., 2] > 0).any(axis=1).sum()),
                revisits=int((data["history"][:, 1] > 0).sum()))


def forward(net, data, batch):
    for i in range(0, len(data["x"]), batch):
        fields = [mx.array(data[k][i:i+batch]) for k in FEATURES]
        logits, value, wdl = net(*fields)
        yield prior_probs(logits, fields[3]), value, wdl


def add_prior(net, data, batch):
    data["prior"] = np.concatenate([np.asarray(p) for p, _, _ in forward(net, data, batch)])
    validate(data)


def evaluate(net, data, batch):
    """Score actual held-out moves. Report both position and game-weighted means."""
    ce, divergence, changed, board_errors = [], [], [], []
    for i, (probs, value, wdl) in enumerate(forward(net, data, batch)):
        ix = slice(i * batch, (i + 1) * batch)
        played = wdl[mx.arange(len(wdl)), mx.array(data["action"][ix])]
        target = mx.array(data["outcome"][ix])
        ce.append(np.asarray(nn.losses.cross_entropy(played, target, reduction="none")))
        board_errors.append(np.asarray(mx.square(mx.sigmoid(value) - target * .5)))
        p, q = data["prior"][ix].astype(float), np.asarray(probs).astype(float)
        divergence.append((p * (np.log(p.clip(1e-38)) - np.log(q.clip(1e-38)))).sum(axis=1))
        changed.append(p.argmax(axis=1) != q.argmax(axis=1))
    errors = np.concatenate(ce).astype(float)
    late = np.count_nonzero(data["x"], axis=1) <= 12
    games, index = np.unique(data["game"], return_inverse=True)
    by_game = np.bincount(index, weights=errors) / np.bincount(index)
    stats = dict(wdl_ce=errors.mean(), game_mean_ce=by_game.mean(),
                 late_ce=errors[late].mean() if late.any() else None,
                 board_mse=float(np.concatenate(board_errors).mean()),
                 policy_kl=np.concatenate(divergence).mean(), changed=int(np.concatenate(changed).sum()))
    return stats, dict(ce=errors, games=games, game_ce=by_game)


def train(net, data, order, *, batch, rate):
    """One pass over the data. The last update may be shorter."""
    net.train()
    optimizer = optim.Adam(learning_rate=rate)
    optimizer.init(net.trainable_parameters())
    state = [net.state, optimizer.state]
    grad = nn.value_and_grad(net, loss)

    @partial(mx.compile, inputs=state, outputs=state)
    def step(*args):
        (_, metrics), grads = grad(net, *args)
        grads, _ = optim.clip_grad_norm(grads, 1.)
        optimizer.update(net, grads)
        return metrics

    totals = np.zeros(3)
    start = monotonic()
    for i in range(0, len(order), batch):
        ids = order[i:i+batch]
        metrics = step(*(mx.array(data[k][ids]) for k in FIELDS))
        mx.eval(metrics, state)
        totals += len(ids) * np.asarray(metrics)
        if not np.isfinite(totals).all():
            raise FloatingPointError("Nonfinite training objective")
    seconds = monotonic() - start
    net.eval()
    if not mx.stack([mx.isfinite(t).all() for _, t in tree_flatten(net.parameters())]).all().item():
        raise FloatingPointError("Nonfinite weights")
    return dict(seconds=seconds, steps=int(optimizer.state["step"].item()),
                mean_losses=(totals / len(order)).tolist())


def fingerprint(net):
    h = hashlib.sha256()
    for key, weight in sorted(tree_flatten(net.parameters())):
        h.update(key.encode())
        h.update(np.asarray(weight).tobytes())
    return h.hexdigest()


def run(parent, play, out, *, holdout=24, seed=6001, batch=128, rate=.00003):
    if batch < 1 or not 0 < rate < np.inf:
        raise ValueError("Expected a positive batch size and learning rate")
    base, parent_info = load_checkpoint(parent, expected="echo")
    out.mkdir(parents=True, exist_ok=False)
    training, dev, partition = prepare(play, parent_info, holdout, seed)
    print("Training", counts(training), "Development", counts(dev), flush=True)
    mx.random.seed(seed)
    initial = Echo3.from_echo(base)
    start_hash = fingerprint(initial)
    for name, data in (("train", training), ("dev", dev)):
        add_prior(initial, data, batch)
        np.savez(out / f"{name}.npz", **data)
    order = np.random.default_rng(seed).permutation(len(training["x"])).astype(np.int32)
    shuffled = shuffled_outcomes(training, seed)
    common = dict(parent_sha256=parent_info["weights_sha256"], games_sha256=partition["games_sha256"],
                  initial_sha256=start_hash, order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                  params=count_params(initial), seed=seed, batch=batch, rate=rate, inference="echo3",
                  train_sha256=digest(out / "train.npz"), dev_sha256=digest(out / "dev.npz"))
    summary = dict(parent=parent_info, split=partition, training=counts(training), dev=counts(dev),
                   shuffled_rows=int((shuffled != training["outcome"]).sum()), mlx=mx.__version__,
                   config=common, initial=evaluate(initial, dev, batch)[0], arms={})
    for arm in ARMS:
        mx.random.seed(seed)
        net = Echo3.from_echo(base, recurrent=arm != "reset")
        if fingerprint(net) != start_hash:
            raise RuntimeError("Trial initializations differ")
        data = {**training, "outcome": shuffled} if arm == "shuffled" else training
        fit = train(net, data, order, batch=batch, rate=rate)
        if fit["steps"] != (len(order) + batch - 1) // batch:
            raise RuntimeError("Incorrect number of updates")
        weights = out / f"{arm}.safetensors"
        net.save_weights(str(weights))
        info = dict(**common, arm=arm, recurrent=net.recurrent, weights_sha256=digest(weights), fit=fit)
        save_json(weights.with_suffix(".json"), info)
        restored, _ = load_student(weights)
        if fingerprint(net) != fingerprint(restored):
            raise RuntimeError("Weights changed on reload")
        stats, raw = evaluate(restored, dev, batch)
        np.savez(out / f"{arm}.npz", **raw)
        summary["arms"][arm] = dict(fit=fit, dev=stats, weights_sha256=info["weights_sha256"])
        print(arm, fit, stats, flush=True)
    save_json(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "play", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--holdout", type=int, default=24)
    parser.add_argument("--seed", type=int, default=6001)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--rate", type=float, default=.00003)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
