"""Compare scalar, feature and shuffled-feature forecasts on the paired games."""

import argparse
from functools import partial
import hashlib
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from benchmarks.data.game_split import disjoint_rows
from benchmarks.data.rev2_bundle import BOOKS
from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.family_eval import load_checkpoint
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.models.future_value import FutureValueStudent
from benchmarks.models.rev2 import build
from benchmarks.training.rev2 import load_model
from benchmarks.training.rev2_adapt import FIELDS, predict, update
from benchmarks.training.rev2_preferences import diagnostic


ARMS = ("scalar", "features", "shuffled")


def shuffled(data, seed):
    """Move complete proposal targets among peers with identical live masks.

    Preserve the scalar target and all terminal masks on the original decision.
    """
    rng = np.random.default_rng([seed, 630701])
    result = data["vector"].copy()
    for late in (False, True):
        for count in (1, 2):
            mask = (data["endgame"][:, None] == late) & (data["live_count"] == count)
            result[mask] = rng.permutation(result[mask])
    return result


def components(model, x, aux, moves, legal, indices, scalar, vector, count):
    (logits, _, _), s, v = model.with_predictions(x, aux, moves, legal)
    rows = mx.arange(len(x))[:, None]
    value_error = mx.square(s[rows, indices] - scalar).mean(1)
    error = mx.square(v[rows, indices] - vector).mean(-1)
    live = count > 0
    feature_error = mx.where(live, error, 0.).sum(1) / mx.maximum(1, live.sum(1))
    return logits, value_error, feature_error


def objective(model, x, aux, moves, legal, indices, scalar, vector, count, old, *, features):
    logits, point, hidden = components(model, x, aux, moves, legal, indices, scalar, vector, count)
    loss = point.mean()
    if features:
        loss = loss + hidden.sum() / mx.maximum(1, (count > 0).any(axis=1).sum())
    ref = nn.log_softmax(mx.where(legal, old, -1e9), axis=-1)
    current = nn.log_softmax(mx.where(legal, logits, -1e9), axis=-1)
    kl = (mx.exp(ref) * (ref - current)).sum(-1).mean()
    return loss + kl, mx.stack([loss, kl])


def adapt(model, data, prior, arm, seed, order, batch, rate, guard):
    if arm not in ARMS:
        raise ValueError("Unknown forecast arm")
    vec = shuffled(data, seed) if arm == "shuffled" else data["vector"]
    return update(model, data, [data["indices"], data["scalar"], vec, data["live_count"], prior],
                  partial(objective, features=arm != "scalar"), order,
                  batch=batch, rate=rate, check=guard)


def errors(model, panel, guard):
    parts = []
    for i in range(0, len(panel["x"]), 64):
        guard()
        keys = [*FIELDS, "indices", "scalar", "vector", "live_count"]
        args = [mx.array(panel[k][i:i+64]) for k in keys]
        _, point, hidden = components(model, *args)
        parts.append(np.asarray(mx.stack([point, hidden], axis=1)))
    a, b = np.concatenate(parts).T
    return dict(points_mse=float(a.mean()), features_mse=float(b[panel["live_count"].any(1)].mean()))


def panels(folder):
    details = read(folder / "manifest.json")
    if details["version"] != 1 or details["books"] != BOOKS:
        raise ValueError("Different forecast data format or exclusions")
    result = []
    for name in ("train", "dev"):
        entry = details["panels"][name]
        with np.load(check(folder / (name + ".npz"), entry["sha256"])) as z:
            data = dict(z)
        n = entry["rows"]
        counts = data["live_count"]
        if (data["vector"].shape != (n, 2, 32) or counts.shape != (n, 2)
                or data["indices"].shape != (n, 2) or (data["indices"] < 0).any()
                or (data["indices"] >= data["legal"].shape[1]).any()
                or (data["indices"][:, 0] == data["indices"][:, 1]).any()
                or data["scalar"].shape != (n, 2) or (counts < 0).any() or (counts > 2).any()
                or not np.isfinite(data["vector"]).all() or not np.isfinite(data["scalar"]).all()
                or (np.abs(data["scalar"]) > 1).any() or data["vector"][counts == 0].any()
                or not counts.any() or any(len(a) != n for a in data.values())
                or not data["legal"][np.arange(n)[:, None], data["indices"]].all()):
            raise ValueError("Malformed future targets")
        result.append(data)
    for key in ("x", "opening_x", "prefix_x"):
        if not disjoint_rows(*(dict(x=d[key]) for d in result)).all():
            raise ValueError(f"Pair split overlaps at {key}")
    return details, *result


def run(data, parent, out, *, seeds, batch, rate, guard):
    """Only the judge and the new projection receive gradients in the adapter."""
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds) or batch < 1 or not 0 < rate < 1:
        raise ValueError("Invalid experiment settings")
    details, train, dev = panels(data)
    size = details["size"]
    _, info = load_checkpoint(parent, expected="echo" if size == "blunder" else "book_echo")
    if details["parent"] != info:
        raise ValueError("Future targets came from a different parent")
    frozen = build(size, "echo")
    frozen.load_weights(str(parent), strict=True)
    frozen.eval()
    prior, reference = (predict(frozen, d, check=guard) for d in (train, dev))
    manifest = digest(data / "manifest.json")
    for i, seed in enumerate(seeds):
        order = np.random.default_rng(seed).permutation(len(prior)).astype(np.int32)
        for arm in (ARMS if i % 2 == 0 else ARMS[::-1]):
            guard()
            dest = out / f"{size}-{arm}-{seed}"
            dest.mkdir(parents=True, exist_ok=True)
            path = dest / "model.safetensors"
            spec = dict(inference="rev2", size=size, variant="echo", passes=2, params=info["params"],
                        parent=info, positions=len(prior), arm="future_" + arm, seed=seed, batch=batch,
                        rate=rate, optimizer="adam", precision="fp32", mlx=mx.__version__,
                        order=hashlib.sha256(order.tobytes()).hexdigest(), forecast_sha256=manifest)
            if (dest / "model.json").exists():
                old = read(dest / "model.json")
                if any(old[k] != v for k, v in spec.items()):
                    raise ValueError("Different forecast trial")
                load_model(path)
                continue
            net = FutureValueStudent(frozen, size)
            trained = adapt(net, train, prior, arm, seed, order, batch, rate, guard)
            raw = predict(net, dev, check=guard)
            folded = net.fold()
            folded.save_weights(str(path))
            restored = build(size, "echo")
            restored.load_weights(str(path), strict=True)
            restored.eval()
            public = predict(restored, dev, check=guard)
            np.testing.assert_allclose(raw, public, rtol=2e-6, atol=2e-5)
            np.testing.assert_array_equal(raw.argmax(1), public.argmax(1))
            save(dest / "model.json", dict(**spec, **trained, weights_sha256=digest(path),
                 errors=errors(net, dev, guard), diagnostic=diagnostic(reference, public, dev)))
            print(dest, trained, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "parent", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[6331, 6332])
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--rate", type=float, default=.00003)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--stop", type=Path, required=True)
    args = p.parse_args()
    mx.set_default_device(mx.cpu)
    if not args.execute:
        details, a, b = panels(args.data)
        if load_checkpoint(args.parent)[1] != details["parent"]:
            p.error("Different parent")
        print("Validated only", details["size"], len(a["x"]), len(b["x"]))
        return

    def guard():
        if args.stop.exists() or (args.out / "STOP").exists():
            raise InterruptedError("Stop requested")
    run(args.data, args.parent, args.out, seeds=args.seeds, batch=args.batch, rate=args.rate, guard=guard)


if __name__ == "__main__":
    main()
