"""Compare Echo with learned move comparisons on identical boards."""

import argparse
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import monotonic

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from benchmarks.models.echo2 import Echo2
from benchmarks.training.scale_screen import evaluate
from benchmarks.training.split_qkv import SplitEcho, _SplitFeatures
from gep.training.core import digest, labeled, save_json
from gep.training.scale_core import Trainer, run_steps


class SplitEcho2(_SplitFeatures, Echo2):
    """Use the same attention projection as the baseline during training."""


BASE_ARMS = ("echo", "policy", "uniform")
PLAYERS = {"echo": SplitEcho, "policy": SplitEcho2,
           "uniform": partial(SplitEcho2, pool="uniform"),
           "centered": partial(SplitEcho2, centered=True)}


def shared_digest(params):
    """Check every common initial tensor, including biases and scratch slots."""
    h = sha256()
    for name, array in sorted(tree_flatten(params)):
        if name != "pair":
            h.update(name.encode())
            h.update(np.asarray(array).tobytes())
    return h.hexdigest()


def inputs(train_path, dev_path):
    seen = set()
    train = labeled(train_path, seen=seen)
    dev = labeled(dev_path, seen=seen)
    # Keep teacher probabilities and their move order in the same file.
    # The value target and development policy always come from the archive.
    with np.load(train_path, allow_pickle=False) as data:
        policy = data["mixed"]
    legal = np.asarray(train[3])
    if (policy.shape != legal.shape or policy.dtype != np.float32
            or not np.isfinite(policy).all() or (policy < 0).any()
            or policy[~legal].any()
            or not np.allclose(policy.sum(1), 1., rtol=0, atol=2e-6)):
        raise ValueError("Invalid mixed training probabilities")
    train[4] = mx.array(policy)
    with np.load(dev_path, allow_pickle=False) as data:
        scores = data["score"]
    return train, dev, scores


def trial(name, seed, train, dev, scores, batch, out, hashes, check_stop):
    factory = PLAYERS[name]
    path = out / f"{name}-{seed}"
    weights = path.with_suffix(".safetensors")
    predictions = path.with_suffix(".npz")
    record = path.with_suffix(".json")
    if any(p.exists() for p in (weights, predictions, record)):
        raise FileExistsError(f"Use a fresh output path for {path.name}")
    n = len(train[0])
    steps = (n + batch - 1) // batch
    order = np.random.default_rng(seed).permutation(n).astype(np.int32)
    trainer = Trainer(name, seed, steps, "muon", "bf16", 32, model_factory=factory)
    initial = shared_digest(trainer.params["weights"])
    if name != "echo" and mx.any(trainer.model.pair != 0).item():
        raise RuntimeError("The initial comparison must be neutral")
    check_stop()
    start = monotonic()
    losses = run_steps(trainer, train, mx.array(order), batch,
                       callback=lambda *_: check_stop())
    elapsed = monotonic() - start
    if trainer.step_number != steps:
        raise RuntimeError("Incomplete schedule")
    trainer.save(weights, weights_only=True)
    model = factory()
    model.load_weights(str(weights), strict=True)
    if shared_digest(model.parameters()) != shared_digest(trainer.params["weights"]):
        raise RuntimeError("Checkpoint changed on reload")
    if name != "echo":
        np.testing.assert_array_equal(model.pair, trainer.params["weights"]["pair"])
        if not mx.any(model.pair != 0).item():
            raise RuntimeError("Comparison weights did not change")
    stats, raw = evaluate(model, dev, scores, batch)
    np.savez(predictions, **raw, metrics=losses)
    result = dict(model=name, seed=seed, positions=n, dev_positions=len(scores),
                  params=trainer.size, steps=steps, batch=batch, optimizer="muon",
                  precision="bf16", seconds=elapsed, boards_per_s=n / elapsed,
                  data=hashes, init=initial, order=sha256(order.tobytes()).hexdigest(),
                  weights=digest(weights), predictions=digest(predictions), **stats)
    save_json(record, result)
    print(path.name, stats, round(n / elapsed), "boards/s", flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path,
                        help="Labeled NPZ with a float32 mixed policy aligned with m")
    parser.add_argument("--dev", required=True, type=Path, help="Disjoint labeled NPZ")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[5201, 5202, 5203])
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--centered", action="store_true", help="Include the V53 follow-up")
    parser.add_argument("--stop", type=Path, help="Optional second stop file")
    args = parser.parse_args(argv)
    if args.batch < 1 or len(args.seeds) != len(set(args.seeds)):
        parser.error("Choose a positive batch size and distinct seeds")

    def check_stop():
        if (args.out / "STOP").exists() or (args.stop and args.stop.exists()):
            raise SystemExit("Stop requested")

    check_stop()
    mx.set_cache_limit(550 * 2**20)
    hashes = dict(train=digest(args.train), dev=digest(args.dev))
    train, dev, scores = inputs(args.train, args.dev)
    args.out.mkdir(parents=True, exist_ok=True)
    arms = list(PLAYERS if args.centered else BASE_ARMS)
    for seed in args.seeds:
        # Rotate execution order to share first-run overhead across conditions.
        records = [trial(name, seed, train, dev, scores, args.batch, args.out,
                         hashes, check_stop) for name in arms]
        if len({(r["init"], r["order"]) for r in records}) != 1:
            raise RuntimeError("Mismatched starting weights or example order")
        arms = arms[1:] + arms[:1]


if __name__ == "__main__":
    main()
