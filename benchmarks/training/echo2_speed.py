"""Measure time and learning together for centered Echo 2 on one labeled shard."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import mlx.core as mx
import numpy as np

from benchmarks.training.depth_warmup import same_state
from benchmarks.training.echo2 import PLAYERS, inputs, shared_digest
from benchmarks.training.scale_screen import evaluate
from gep.training.core import digest, save_json
from gep.training.scale_core import Trainer, run_steps


CONFIGS = {"full128": (128, False), "early128": (128, True),
           "full64": (64, False), "early64": (64, True), "full256": (256, False)}
REPLAY = {"full128": CONFIGS["full128"], "replay128": (128, True)}


def example_order(size, seed, replay=False):
    order = np.random.default_rng(seed).permutation(size)
    if replay:
        # Keep the first pass identical. Spend a fraction of the time saved
        # by early single reads revisiting a random 3/16 of those boards.
        extra = np.random.default_rng(seed + 100000).permutation(size)[:3 * size // 16]
        order = np.concatenate([order, extra])
    return order.astype(np.int32)


def fit(name, seed, train, dev, scores, out, hashes, check):
    batch, staged = (CONFIGS | REPLAY)[name]
    order = example_order(len(train[0]), seed, name == "replay128")
    n = len(order)
    if n % (4 * batch) or n < 16384:
        raise ValueError("Use at least 16,384 rows with four equal quarters of full batches")
    path = out / f"{name}-{seed}"
    weights = path.with_suffix(".safetensors")
    predictions = path.with_suffix(".npz")
    record = path.with_suffix(".json")
    if any(p.exists() for p in (weights, predictions, record)):
        raise FileExistsError(path)
    factory = PLAYERS["centered"]
    steps = n // batch
    warmup = 4096 // batch

    def new(resume=None):
        return Trainer("centered", seed, steps, "muon", "bf16", warmup,
                       resume=resume, model_factory=factory)

    check()
    trainer = new()
    initial = shared_digest(trainer.params["weights"])
    if staged:
        trainer.model.passes = 1
    ids = mx.array(order)
    mx.eval(ids, train)
    metrics, curve = [], []
    elapsed = 0.
    switch_seconds = 0.
    for quarter in range(4):
        start = monotonic()
        if staged and quarter == 2:
            # Retrace the loop with two passes. Preserve every optimizer buffer.
            with TemporaryDirectory(dir=out) as tmp:
                state = Path(tmp) / "switch.safetensors"
                trainer.save(state)
                full = new(state)
                if not same_state(trainer, full) or full.step_number != steps // 2:
                    raise RuntimeError("Optimizer state changed at the depth switch")
                trainer = full
            switch_seconds = monotonic() - start
        end = (quarter + 1) * n // 4
        metrics.append(run_steps(trainer, train, ids[quarter * n // 4:end], batch,
                                 callback=lambda *_: check()))
        elapsed += monotonic() - start
        row = dict(seen=end, seconds=elapsed, passes=trainer.model.passes)
        if quarter == 2:
            # Measure the pre-cooldown player outside the optimizer clock.
            probe = factory()
            probe.update(trainer.params["weights"])
            row.update(evaluate(probe, dev, scores, 128)[0])
        curve.append(row)
    if trainer.step_number != steps or trainer.model.passes != 2:
        raise RuntimeError("Wrong final step or depth")
    trainer.save(weights, weights_only=True)
    model = factory()
    model.load_weights(str(weights), strict=True)
    if shared_digest(model.parameters()) != shared_digest(trainer.params["weights"]):
        raise RuntimeError("Reload changed the player")
    np.testing.assert_array_equal(model.pair, trainer.params["weights"]["pair"])
    stats, raw = evaluate(model, dev, scores, 128)
    curve[-1].update(stats)
    np.savez(predictions, **raw, metrics=np.concatenate(metrics))
    result = dict(model=name, inference="centered", seed=seed, positions=n,
                  dev_positions=len(scores), batch=batch, steps=steps, warmup=warmup,
                  params=trainer.size, precision="bf16", optimizer="muon",
                  seconds=elapsed, boards_per_s=n / elapsed, switch_seconds=switch_seconds,
                  data=hashes, init=initial, order=sha256(order.tobytes()).hexdigest(),
                  first_pass=sha256(order[:len(train[0])].tobytes()).hexdigest(),
                  weights=digest(weights), predictions=digest(predictions), curve=curve, **stats)
    save_json(record, result)
    print(path.name, stats, round(n / elapsed), "boards/s", flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--replay", action="store_true", help="Run the V58 time comparison")
    parser.add_argument("--stop", type=Path)
    args = parser.parse_args(argv)
    seeds = args.seeds or ([5801, 5802, 5803] if args.replay else [5601, 5602, 5603])
    if min(seeds) < 0 or len(seeds) != len(set(seeds)):
        parser.error("Choose distinct nonnegative seeds")

    def check():
        if (args.out / "STOP").exists() or (args.stop and args.stop.exists()):
            raise SystemExit("Stop requested")

    check()
    mx.set_cache_limit(550 * 2**20)
    hashes = dict(train=digest(args.train), dev=digest(args.dev))
    train, dev, scores = inputs(args.train, args.dev)
    args.out.mkdir(exist_ok=True, parents=True)
    arms = list(REPLAY if args.replay else CONFIGS)
    for seed in seeds:
        records = [fit(name, seed, train, dev, scores, args.out, hashes, check)
                   for name in arms]
        if len({(r["init"], r["first_pass"]) for r in records}) != 1:
            raise RuntimeError("Unmatched initialization or shuffle")
        arms = arms[::-1] if args.replay else arms[2:] + arms[:2]


if __name__ == "__main__":
    main()
