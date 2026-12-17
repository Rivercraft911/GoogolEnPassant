"""Adapt a frozen Echo to two-move comparisons and their swapped-label controls."""
import argparse
from functools import partial
import hashlib
from pathlib import Path
from time import monotonic

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from benchmarks.data.game_split import disjoint_rows
from benchmarks.evaluation.family_eval import load_checkpoint
from benchmarks.models.rev2 import build
from benchmarks.reporting.rev2_pairs import bootstrap, verify
from benchmarks.training.rev2 import checked, fingerprint, read
from benchmarks.training.scale_screen import evaluate
from gep.training.core import digest, labeled, save_json


FIELDS = ("x", "aux", "m", "legal")
HORIZONS = ("reply", "eight", "terminal")


def targets(scores, horizon, swapped):
    """Reward the first proposal for outperforming the second against both rivals on average."""
    values = scores[..., HORIZONS.index(horizon)].mean(axis=-1)
    gap = values[:, 0] - values[:, 1]
    return .5 + (-.5 if swapped else .5) * gap


def loss(logits, legal, indices, prior, target):
    """Change in pair log odds, regularized on the full legal distribution."""
    z = mx.where(legal, logits, -1e9)
    ref = mx.where(legal, prior, -1e9)
    delta = mx.take_along_axis(z - ref, indices, axis=1)
    binary = nn.losses.binary_cross_entropy(
        delta[:, 0] - delta[:, 1], target, with_logits=True, reduction="mean")
    logp = nn.log_softmax(ref, axis=-1)
    kl = (mx.exp(logp) * (logp - nn.log_softmax(z, axis=-1))).sum(-1).mean()
    return binary + kl, mx.stack([binary, kl])


def predict(net, data, batch=64):
    chunks = []
    for i in range(0, len(data["x"]), batch):
        args = [mx.array(data[k][i:i+batch]) for k in FIELDS]
        chunks.append(np.asarray(net(*args)[0]))
    logits = np.concatenate(chunks)
    if not np.isfinite(logits).all() or not (logits[~data["legal"]] < -1e7).all():
        raise ValueError("Nonfinite or unmasked policy")
    return logits


def diagnostic(prior, logits, dev):
    """Grade only observed alternatives. Report third moves without inventing their outcomes."""
    indices = dev["indices"]
    old, new = [np.take_along_axis(z, indices, 1) for z in (prior, logits)]
    points = dev["scores"][..., -1].mean(axis=2)
    i = np.arange(len(old))
    gain = points[i, new.argmax(1)] - points[i, old.argmax(1)]
    change = (new[:, 0] - new[:, 1]) - (old[:, 0] - old[:, 1])
    aligned = change * (points[:, 0] - points[:, 1])
    intervals = bootstrap(np.column_stack([gain, aligned]), dev["endgame"])
    full = logits.argmax(1)
    other = (full[:, None] != indices).all(axis=1)
    return dict(roots=len(gain), restricted_changes=int((new.argmax(1) != old.argmax(1)).sum()),
                restricted_gain=float(gain.mean()), restricted_ci95=intervals[0].tolist(),
                margin_alignment=float(aligned.mean()), alignment_ci95=intervals[1].tolist(),
                unrestricted_changes=int((full != prior.argmax(1)).sum()), other=int(other.sum()))


def adapt(net, data, prior, target, order, *, batch, rate, check=lambda: None):
    net.train()
    optimizer = optim.Adam(learning_rate=rate)
    optimizer.init(net.trainable_parameters())
    state = [net.state, optimizer.state]

    def objective(net, x, aux, m, legal, indices, old, desired):
        return loss(net(x, aux, m, legal)[0], legal, indices, old, desired)

    grad = nn.value_and_grad(net, objective)

    @partial(mx.compile, inputs=state, outputs=state)
    def step(*args):
        (_, metrics), grads = grad(net, *args)
        optimizer.update(net, grads)
        return metrics

    start = monotonic()
    totals = np.zeros(2)
    fields = [data[k] for k in (*FIELDS, "indices")] + [prior, target]
    for i in range(0, len(order), batch):
        check()
        ids = order[i:i+batch]
        metrics = step(*(mx.array(a[ids]) for a in fields))
        mx.eval(metrics, state)
        totals += len(ids) * np.asarray(metrics)
        if not np.isfinite(totals).all():
            raise FloatingPointError("Invalid preference objective")
    net.eval()
    return dict(train_s=monotonic() - start, steps=int(optimizer.state["step"].item()),
                mean_losses=(totals / len(order)).tolist())


def run(parent, train, dev, ordinary, out, *, seeds, batch=64, rate=.00003, check=lambda: None):
    if batch < 1 or not 0 < rate < 1 or len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Invalid training schedule")
    check()
    _, base = load_checkpoint(parent, expected="echo")
    data, _, source = verify(train)
    held, _, diagnostic_meta = verify(dev)
    if (source["models"]["blunder"] != base or source["models"] != diagnostic_meta["models"]
            or source["seed"] == diagnostic_meta["seed"]):
        raise ValueError("Check both panels' frozen players and seeds")
    boards = labeled(ordinary)
    with np.load(ordinary) as z:
        scores = z["score"]
    for panel in (data, held):
        if not disjoint_rows(panel, dict(x=np.asarray(boards[0]))).all():
            raise ValueError("Ordinary development position in pairs")
    for key in ("x", "prefix_x", "opening_x"):
        if not disjoint_rows(dict(x=data[key]), dict(x=held[key])).all():
            raise ValueError(f"Overlapping preference data at {key}")

    def clone(path):
        model = build("blunder", "echo")
        model.load_weights(str(path), strict=True)
        model.eval()
        return model

    frozen = clone(parent)
    prior, reference = predict(frozen, data), predict(frozen, held)
    initial = evaluate(frozen, boards, scores, 128)[0]
    print("Frozen", initial, flush=True)
    for seed in seeds:
        order = np.random.default_rng(seed).permutation(len(prior)).astype(np.int32)
        for horizon in HORIZONS:
            for swapped in (False, True):
                check()
                arm = horizon + ("-swapped" if swapped else "")
                dest = out / f"blunder-{arm}-{seed}"
                dest.mkdir(parents=True, exist_ok=True)
                path = dest / "model.safetensors"
                record = dest / "model.json"
                spec = dict(inference="rev2", size="blunder", variant="echo", passes=2,
                            params=base["params"], parent=base, positions=len(order), arm=arm,
                            seed=seed, batch=batch, rate=rate, optimizer="adam", precision="fp32",
                            mlx=mx.__version__, order=hashlib.sha256(order.tobytes()).hexdigest(),
                            train_sha256=source["pairs_sha256"], dev_sha256=diagnostic_meta["pairs_sha256"],
                            ordinary_sha256=digest(ordinary), parent_dev=initial)
                if record.exists():
                    old = read(record)
                    if any(old[k] != v for k, v in spec.items()):
                        raise ValueError("Different preference trial")
                    checked(path, old["weights_sha256"])
                    continue
                net = clone(parent)
                target = targets(data["scores"], horizon, swapped)
                info = adapt(net, data, prior, target, order, batch=batch, rate=rate, check=check)
                if info["steps"] != (len(order) + batch - 1) // batch:
                    raise RuntimeError("Wrong number of updates")
                net.save_weights(str(path))
                restored = clone(path)
                if fingerprint(restored.parameters()) != fingerprint(net.parameters()):
                    raise ValueError("Reload changed weights")
                report = diagnostic(reference, predict(restored, held), held)
                stats = evaluate(restored, boards, scores, 128)[0]
                save_json(record, dict(**spec, **info, dev=stats, diagnostic=report,
                                       weights_sha256=digest(path)))
                print(dest, report, stats, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "train", "dev", "ordinary", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[6141, 6142])
    p.add_argument("--stop", type=Path, action="append", default=[])
    args = vars(p.parse_args())
    stops = args.pop("stop")

    def check():
        if any(path.exists() for path in stops):
            raise SystemExit("Stop requested")

    mx.set_default_device(mx.cpu)
    run(**args, check=check)


if __name__ == "__main__":
    main()
