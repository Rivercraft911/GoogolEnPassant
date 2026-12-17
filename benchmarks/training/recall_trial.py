"""Compare EchoWorkspace and EchoRecall on the same ordinary training rows.

Provide the EchoWorkspace weights, its training .npz shard and a new output
folder. Teacher arms also need a Pawn weights file. The teacher is used only
during training. Each arm starts afresh, trains only its move scorer, and
writes a weights-only checkpoint plus a reproducibility report.
"""
import argparse
import hashlib
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np


SEED = 171201
ARMS = ("replay", "distill", "pair", "recall-replay", "recall-distill", "recall-pair")
PAIR = {"pair", "recall-pair"}
TEACHER = PAIR | {"distill", "recall-distill"}
HEADS = ("query", "key", "content", "pq", "pk", "exchange", "judge", "delta",
         "write", "before", "after")


def sample(shard, rows, smoke, order_seed=None, *, seed=SEED, skip=0):
    """Match the pilot's permutation and policy conversion on a single shard."""
    from gep.data.prepare import validate_inputs

    with np.load(shard, allow_pickle=False) as data:
        size = len(data["count"])
        if skip < 0 or size < rows + skip or (not smoke and size != 500_000):
            raise ValueError("Expected a 500k training shard, or at least 16 rows for --smoke")
        indices = np.random.default_rng(seed).permutation(size)[skip:skip + rows]
        if order_seed is not None:
            indices = indices[np.random.default_rng(order_seed).permutation(rows)]
        x, a, moves, counts, scores = (data[k][indices] for k in ("x", "aux", "m", "count", "score"))
    legal = validate_inputs(x, a, moves, counts, minimum=2)
    if scores.shape != legal.shape or scores.dtype != np.float32:
        raise ValueError("Expected float32 training scores aligned with legal moves")
    scored = scores != -1
    if (not np.isfinite(scores).all() or not scored.any(axis=1).all()
            or ((~legal | (scores < 0) | (scores > 1)) & scored).any()):
        raise ValueError("Invalid training scores")
    policy = np.where(scored, np.exp((scores - scores.max(axis=1, keepdims=True)) / .02), 0.)
    policy /= policy.sum(axis=1, keepdims=True)
    inputs = [mx.array(t, dtype=mx.int32) for t in (x, a, moves)] + [mx.array(legal)]
    return inputs, mx.array(policy), hashlib.sha256(indices.tobytes()).hexdigest()


def scorer(model, recall, steps):
    model.train()
    model.freeze()
    for name in HEADS:
        getattr(model, name).unfreeze()
    extras = ["slots", "gain"] + (["recall_gate"] if recall else [])
    model.unfreeze(keys=extras, recurse=False)
    trainable = dict(tree_flatten(model.trainable_parameters()))
    if {k.split(".")[0] for k in trainable} != set(HEADS).union(extras):
        raise ValueError("Unexpected trainable parameter set")

    def adam(rate):
        lr = optim.cosine_decay(rate, steps, end=rate * .1)
        return optim.AdamW(learning_rate=lr, weight_decay=0.)

    optimizer = adam(.0005)
    if recall:
        optimizer = optim.MultiOptimizer([adam(.015), optimizer],
                                         [lambda name, w: name == "recall_gate"])
    optimizer.init(model.trainable_parameters())
    return optimizer, trainable


def loss(player, x, aux, moves, legal, target, *extra):
    logits = player(x, aux, moves, legal)[0]
    ce = mx.logsumexp(logits, axis=1) - (logits * target).sum(axis=1)
    if extra:
        # The original model fixes the two candidates. Keep the teacher's
        # mass on them so unrelated moves can still outweigh this term.
        indices, teacher = extra
        pair = mx.take_along_axis(logits, indices, axis=1)
        weights = mx.take_along_axis(teacher, indices, axis=1)
        ce = ce + .5 * (weights * (mx.logsumexp(pair, axis=1, keepdims=True) - pair)).sum(axis=1)
    return ce.mean()


def fit(arm, args, data, labels, teacher, pair, order, hashes, batch, steps, *, encoded=False):
    from gep.models.echo_recall import EchoRecall
    from gep.models.echo_workspace import EchoWorkspace
    from gep.models.backbone import count_params
    from gep.play import load_player
    from gep.training.core import digest, save_json

    recall = arm.startswith("recall-")
    if encoded:
        if recall:
            raise ValueError("Cached board features require the original EchoWorkspace scorer")

        class FromFeatures(EchoWorkspace):
            def features(self, pieces, aux):
                if pieces.ndim != 3 or pieces.shape[1:] != (64, 96):
                    raise ValueError("Expected frozen square features")
                return pieces

        model = FromFeatures()
        model.load_weights(str(args.base), strict=True)
    else:
        model = EchoRecall.from_workspace(args.base) if recall else load_player(args.base, arch="echo-workspace")
    size = count_params(model)
    if size != (470558 if recall else 470494) or size * 2 >= 942057:
        raise ValueError("Unexpected student parameter count")
    optimizer, trainable = scorer(model, recall, steps)
    initial = {k: np.asarray(v).copy() for k, v in tree_flatten(model.parameters())}
    state = [model.state, optimizer.state]
    mx.eval(state)
    gradient = nn.value_and_grad(model, loss)

    def step(*inputs):
        value, grads = gradient(model, *inputs)
        grads, norm = optim.clip_grad_norm(grads, 1.)
        optimizer.update(model, grads)
        return value, norm

    if args.gpu:
        step = mx.compile(step, inputs=state, outputs=state)
    losses = []
    for i in range(steps):
        ix = slice(i * batch, (i + 1) * batch)
        target = labels[ix]
        if arm in TEACHER:
            target = .25 * target + .75 * teacher[ix]
        extra = (pair[ix], teacher[ix]) if arm in PAIR else ()
        value, norm = step(*(v[ix] for v in data), target, *extra)
        mx.eval(state, value, norm)
        if encoded and i % 128 == 0:
            print(arm, i, "of", steps, "loss", value.item(), flush=True)
        if not np.isfinite([value.item(), norm.item()]).all():
            raise FloatingPointError(f"Unstable {arm} at step {i + 1}")
        losses.append(value.item())

    changes = {}
    trained = dict(tree_flatten(model.parameters()))
    for key, tensor in trained.items():
        current = np.asarray(tensor)
        if not np.isfinite(current).all():
            raise FloatingPointError(f"Non-finite weights in {key}")
        if key in trainable:
            changes[key] = float(np.linalg.norm(current - initial[key]))
        elif not np.array_equal(current, initial[key]):
            raise ValueError(f"Frozen parameter changed in {key}")
    if changes["judge.weight"] == 0 or (recall and changes["recall_gate"] == 0):
        raise ValueError("Expected updates to the scorer and any active gates")
    folder = args.out / arm
    folder.mkdir()
    out = folder / "model.safetensors"
    model.save_weights(str(out))
    reloaded = EchoRecall() if recall else EchoWorkspace()
    reloaded.load_weights(str(out), strict=True)
    for key, value in tree_flatten(reloaded.parameters()):
        np.testing.assert_array_equal(value, trained[key])
    report = dict(arm=arm, seed=getattr(args, "selection_seed", SEED), order_seed=args.order_seed, steps=steps, batch=batch, rows=steps * batch,
                  smoke=args.smoke, device="gpu" if args.gpu else "cpu", parameters=size,
                  trainable=sum(v.size for v in trainable.values()), start=hashes["base"],
                  shard=hashes["shard"], teacher=hashes["teacher"] if arm in TEACHER else None,
                  checkpoint=digest(out), changes=changes, first=losses[0], last=losses[-1], order=order)
    save_json(folder / "result.json", report)
    print(arm, size, "parameters", steps, "steps", "final batch loss", losses[-1], flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "shard", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["replay", "recall-replay"])
    parser.add_argument("--order-seed", type=int,
                        help="Reshuffle only the selected rows after sampling with seed 171201")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke", action="store_true", help="Two CPU updates on eight rows each")
    group.add_argument("--gpu", action="store_true", help="Compile and run on GPU instead of CPU")
    args = parser.parse_args(argv)
    need_teacher = bool(TEACHER.intersection(args.arms))
    if args.order_seed is not None and args.order_seed < 0:
        parser.error("Choose a nonnegative --order-seed")
    if need_teacher and not args.teacher:
        parser.error("Distillation and pair arms require --teacher")
    if args.out.exists() or len(set(args.arms)) != len(args.arms):
        parser.error("Choose a fresh output folder and distinct arms")
    mx.set_default_device(mx.gpu if args.gpu else mx.cpu)
    from gep.evaluation.evaluate import predict
    from gep.play import load_player
    from gep.training.core import digest

    batch, steps = (8, 2) if args.smoke else (128, 128)
    paths = {"base": args.base, "shard": args.shard}
    if need_teacher:
        paths["teacher"] = args.teacher
    hashes = {k: digest(v) for k, v in paths.items()}
    data, labels, order = sample(args.shard, batch * steps, args.smoke, args.order_seed)

    def fixed_logits(path, name):
        player = load_player(path, arch=name)
        if args.smoke:
            return player(*data)[0]
        return predict(player, data, batch=batch)[0]

    teacher = pair = None
    if need_teacher:
        logits = fixed_logits(args.teacher, "pawn")
        teacher = mx.softmax(logits, axis=1)
        if not mx.isfinite(teacher).all().item() or mx.any(teacher * ~data[-1]).item():
            raise ValueError("Invalid legal policy from teacher")
    if PAIR.intersection(args.arms):
        scores = fixed_logits(args.base, "echo-workspace")
        pair = mx.argsort(-scores, axis=1)[:, :2].astype(mx.int32)
        if not mx.take_along_axis(data[-1], pair, axis=1).all().item():
            raise ValueError("Reference pair includes an illegal move")
    args.out.mkdir(parents=True)
    for arm in args.arms:
        fit(arm, args, data, labels, teacher, pair, order, hashes, batch, steps)
        mx.clear_cache()
    if hashes != {k: digest(v) for k, v in paths.items()}:
        raise ValueError("Input files changed during the experiment")


if __name__ == "__main__":
    main()
