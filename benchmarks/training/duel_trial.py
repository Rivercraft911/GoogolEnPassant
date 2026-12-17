"""Train EchoWorkspace with matched data, then compare two 512-weight margins.

Use training shards only. See docs/results/duel.md for the seed and checkpoint protocol.
"""

import argparse
import hashlib
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from gep.models.duel import Duel
from gep.models.echo_workspace import EchoWorkspace
from gep.evaluation.evaluate import predict
from gep.models.backbone import count_params
from gep.play import load_player
from gep.training.core import digest, save_json

from .recall_trial import fit, sample


def pair_loss(head, features, gap, weights):
    """Conditional binary cross-entropy weighted by probability on this pair."""
    margin = gap + head(features)
    return (weights[:, 0] * mx.logaddexp(0., -margin)
            + weights[:, 1] * mx.logaddexp(0., margin)).mean()


def train_step(head, steps, compiled):
    lr = optim.cosine_decay(.003, steps, end=.0003)
    optimizer = optim.Adam(learning_rate=lr)
    optimizer.init(head.trainable_parameters())
    state = [head.state, optimizer.state]
    mx.eval(state)
    loss_grad = nn.value_and_grad(head, pair_loss)

    def step(features, gap, weights):
        loss, grads = loss_grad(head, features, gap, weights)
        grads, norm = optim.clip_grad_norm(grads, 1.)
        optimizer.update(head, grads)
        return loss, norm

    if compiled:
        step = mx.compile(step, inputs=state, outputs=state)
    return step, state


class FrozenScorer(EchoWorkspace):
    """Allow the scorer to consume precomputed, frozen board representations."""

    def features(self, pieces, aux):
        if pieces.ndim != 3 or pieces.shape[1:] != (64, 96):
            raise ValueError("Expected frozen square features")
        return pieces


def train_comparators(folder, data, targets, *, batch=128, compiled=True, encoded=False):
    """Freeze one distilled player and update only each comparator's two vectors."""
    path = folder / "distill" / "model.safetensors"
    reference = FrozenScorer()
    reference.load_weights(str(path), strict=True)
    reference.eval()
    if len(targets) % batch:
        raise ValueError("Expected complete batches")
    steps = len(targets) // batch
    arms = ("flat", "latent")
    players = {arm: Duel.from_workspace(path) for arm in arms}
    both = players["latent"]
    if count_params(both) != 471006 or count_params(both.duel) != 512:
        raise ValueError("Unexpected player size")
    trainers = {arm: train_step(net.duel, steps, compiled) for arm, net in players.items()}

    def extract(x, aux, moves, legal, policy):
        z = x if encoded else both.features(x, aux)
        logits = reference(z, aux, moves, legal)[0]
        pair = mx.argsort(-logits, axis=1)[:, :2].astype(mx.int32)
        valid = mx.take_along_axis(legal, pair, axis=1)
        top = mx.take_along_axis(logits, pair, axis=1)
        weights = mx.take_along_axis(policy, pair, axis=1)
        context = both._context(z, moves, legal)[3]
        flat = both._contrast(context, pair, False)
        latent = both._contrast(context, pair, True)
        return flat, latent, top[:, 0] - top[:, 1], weights, valid.all()

    if compiled:
        extract = mx.compile(extract)
    curves = {key: [] for key in arms}
    for i in range(steps):
        ix = slice(i * batch, (i + 1) * batch)
        a, b, gap, weight, valid = extract(*(v[ix] for v in data), targets[ix])
        metrics = []
        for arm, features in zip(arms, (a, b), strict=True):
            update, state = trainers[arm]
            loss, norm = update(features, gap, weight)
            metrics.append((loss, norm))
        mx.eval(metrics, valid, [t[1] for t in trainers.values()])
        if not valid.item() or not np.isfinite([[v.item() for v in row] for row in metrics]).all():
            raise ValueError("Invalid candidate pair or unstable update")
        for arm, (loss, _) in zip(arms, metrics, strict=True):
            curves[arm].append(loss.item())
        if i % 128 == 0:
            print("pair step", i, "of", steps, [curves[arm][-1] for arm in arms], flush=True)
    frozen = dict(tree_flatten(reference.parameters()))
    for arm, player in players.items():
        dest = folder / arm
        dest.mkdir()
        out = dest / "model.safetensors"
        player.save_weights(str(out))
        check = Duel()
        check.load_weights(str(out), strict=True)
        if not mx.abs(check.duel.score).max().item() > 0:
            raise ValueError("No change to the comparator")
        actual = dict(tree_flatten(check.parameters()))
        if set(actual) - set(frozen) != {"duel.score", "duel.gate"}:
            raise ValueError("Unexpected new weights")
        for k, v in tree_flatten(player.parameters()):
            if not np.isfinite(np.asarray(v)).all():
                raise ValueError("Non-finite weights")
            np.testing.assert_array_equal(actual[k], v)
            if k in frozen:
                np.testing.assert_array_equal(actual[k], frozen[k])
        save_json(dest / "result.json", dict(arm=arm, start=digest(path), checkpoint=digest(out),
                  parameters=count_params(check), trainable=count_params(check.duel), batch=batch,
                  steps=steps, rows=len(targets), first=curves[arm][0], last=curves[arm][-1]))
        print(arm, count_params(check), "parameters", steps, "updates", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--shards", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Run on CPU using 16 rows per shard")
    args = parser.parse_args(argv)
    if args.out.exists() or len(set(args.shards)) != len(args.shards):
        parser.error("Use a new output directory and distinct shards")
    args.gpu = not args.smoke
    mx.set_default_device(mx.gpu if args.gpu else mx.cpu)
    args.selection_seed = [171201 + i for i in range(len(args.shards))]
    args.order_seed = 171212
    rows, batch, skip = (16, 8, 0) if args.smoke else (65536, 128, 16384)
    hashes = dict(base=digest(args.base), teacher=digest(args.teacher),
                  shard=[digest(p) for p in args.shards])
    if len(set(hashes["shard"])) != len(args.shards):
        parser.error("Duplicate training shards")
    parts, policies, teachers = [], [], []
    oracle = load_player(args.teacher, arch="pawn")
    for seed, shard in zip(args.selection_seed, args.shards, strict=True):
        data, labels, _ = sample(shard, rows, args.smoke, seed=seed, skip=skip)
        z = predict(oracle, data, batch=batch)[0] if args.gpu else oracle(*data)[0]
        t = mx.softmax(z, axis=1)
        if not mx.isfinite(t).all().item() or mx.any(t * ~data[-1]).item():
            raise ValueError("Invalid teacher probabilities")
        parts.append(data)
        policies.append(labels)
        teachers.append(t)
    order = np.random.default_rng(args.order_seed).permutation(rows * len(parts))
    index = mx.array(order, mx.int32)
    inputs = [mx.concatenate(col)[index] for col in zip(*parts, strict=True)]
    policy = mx.concatenate(policies)[index]
    teacher = mx.concatenate(teachers)[index]
    fingerprint = hashlib.sha256(order.tobytes()).hexdigest()
    args.out.mkdir(parents=True)
    for arm in ("distill", "replay"):
        fit(arm, args, inputs, policy, teacher, None, fingerprint, hashes, batch, len(order) // batch)
        mx.clear_cache()
    train_comparators(args.out, inputs, .25 * policy + .75 * teacher,
                      batch=batch, compiled=args.gpu)


if __name__ == "__main__":
    main()
