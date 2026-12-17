"""Train on a fixed board order and evaluate archived moves at matched steps."""

import argparse
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import mlx.core as mx
import numpy as np

from benchmarks.models.hinge import HingeEcho
from benchmarks.models.scale_family import SPECS, build
from benchmarks.models.stream_echo import StreamEcho
from benchmarks.models.widen import NAMES, SIZES, make_large
from benchmarks.training.depth_warmup import same_state
from gep.models.backbone import count_params
from gep.models.baseline import PawnBaseline
from gep.training.core import digest, labeled, save_json
from gep.training.scale_core import Trainer, run_steps

MODELS = {name: partial(build, name) for name in SPECS}
MODELS.update(pawn=PawnBaseline, hinge=HingeEcho, streams=StreamEcho, staged=MODELS["echo"])
MODELS.update({f"{size}_{name}": partial(make_large, name, size)
               for size in SIZES for name in NAMES})
PREFIX = {"staged": "once", **{f"{size}_staged": f"{size}_once" for size in SIZES}}


def evaluate(model, dev, scores, batch):
    """Use every legal move in the denominator. Archive ties count as hits."""
    model.eval()
    rows = []
    for start in range(0, len(scores), batch):
        inputs = [x[start:start + batch] for x in dev[:4]]
        rows.append(np.asarray(model(*inputs)[0]))
    logits = np.concatenate(rows).astype(np.float64)
    legal = np.asarray(dev[3])
    if not np.isfinite(logits).all() or (logits[~legal] > -1e7).any():
        raise FloatingPointError("Invalid policy logits")
    pred = logits.argmax(axis=1)
    indices = np.arange(len(pred)), pred
    if not legal[indices].all():
        raise ValueError("Illegal choice")
    shift = logits - logits.max(axis=1, keepdims=True)
    ce = np.log(np.exp(shift).sum(1)) - (np.asarray(dev[4]) * shift).sum(1)
    observed = scores[indices]
    hit = observed == scores.max(axis=1)
    stats = dict(hits=int(hit.sum()), ce=float(ce.mean()), unscored=int((observed < 0).sum()))
    return stats, dict(pred=pred, hit=hit, loss=ce)


def trial(name, seed, train, dev, scores, batch, directory, hashes):
    path = directory / f"{name}-{seed}"
    weights = path.with_suffix(".safetensors")
    predictions = path.with_suffix(".npz")
    record = path.with_suffix(".json")
    if any(p.exists() for p in (weights, predictions, record)):
        raise FileExistsError(f"Choose a fresh output directory for {path.name}")
    size = len(train[0])
    steps = (size + batch - 1) // batch
    factory = MODELS[name]
    first = MODELS[PREFIX.get(name, name)]
    trainer = Trainer(name, seed, steps, "muon", "bf16", 32, model_factory=first)
    order = mx.arange(size, dtype=mx.int32)
    start = time.monotonic()
    if name in PREFIX:
        # Rebuild the compiled graph so the second pass takes effect. Keep
        # optimizer moments and step counters on the original schedule.
        cut = (steps // 2) * batch
        prefix = run_steps(trainer, train, order[:cut], batch)
        with TemporaryDirectory(dir=directory) as tmp:
            checkpoint = Path(tmp) / "switch.safetensors"
            trainer.save(checkpoint)
            full = Trainer(name, seed, steps, "muon", "bf16", 32,
                           resume=checkpoint, model_factory=factory)
            if not same_state(trainer, full) or full.step_number != steps // 2:
                raise RuntimeError("State changed when switching depth")
        trainer = full
        suffix = run_steps(trainer, train, order[cut:], batch)
        metrics = np.concatenate([prefix, suffix])
    else:
        metrics = run_steps(trainer, train, order, batch)
    elapsed = time.monotonic() - start
    if trainer.step_number != steps:
        raise RuntimeError("Optimizer did not finish the schedule")
    trainer.save(weights, weights_only=True)
    trainer.model.update(trainer.params["weights"])
    stats, raw = evaluate(trainer.model, dev, scores, batch)
    clone = factory()
    clone.load_weights(str(weights), strict=True)
    clone.eval()
    if count_params(clone) != trainer.size:
        raise ValueError("Parameter count changed on reload")
    restored = clone(*(x[:batch] for x in dev[:4]))[0].argmax(-1)
    np.testing.assert_array_equal(raw["pred"][:batch], np.asarray(restored))
    np.savez(predictions, **raw, metrics=metrics)
    save_json(record, dict(model=name, seed=seed, params=trainer.size, positions=size,
                           dev_positions=len(scores), steps=steps, batch=batch, optimizer="muon",
                           warmup=min(32, max(1, int(steps * .75) // 2)), precision="bf16",
                           seconds=elapsed, boards_per_s=size / elapsed, weights=digest(weights),
                           predictions=digest(predictions), **hashes, **stats))
    print(path.name, stats, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path, help="Ordered labeled NPZ")
    parser.add_argument("--dev", required=True, type=Path, help="Disjoint labeled NPZ")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--models", nargs="+", required=True, choices=tuple(MODELS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[2601])
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()
    if args.batch <= 0:
        parser.error("Batch size must be positive")
    mx.set_cache_limit(550 * 2**20)
    hashes = dict(train=digest(args.train), dev=digest(args.dev))
    seen = set()
    train = labeled(args.train, seen=seen)
    dev = labeled(args.dev, seen=seen)
    with np.load(args.dev, allow_pickle=False) as archive:
        scores = archive["score"]
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for name in args.models:
            trial(name, seed, train, dev, scores, args.batch, args.out, hashes)


if __name__ == "__main__":
    main()
