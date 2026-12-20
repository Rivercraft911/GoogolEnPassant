"""Compare full Book updates at similar parameter counts and different matrix shapes."""

import argparse
from dataclasses import asdict
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import BLOCK, check
from benchmarks.evaluation.rev2_matches import digest, save
from benchmarks.models.rev2 import build
from benchmarks.models.scale_family import SPECS, ScaledEcho, Spec
from benchmarks.training import rev2
from benchmarks.training.rev2_batched_muon import batched_muon
from benchmarks.training.rev2_confirm import trainer_lock
from benchmarks.training.split_qkv import _SplitFeatures
from benchmarks.training.v64_scale import BATCH, FIRST, WARMUP, WEIGHTS, guard
from benchmarks.training.v64_speed import orders, summarize
from gep.training.scale_core import Trainer, run_steps


# All configurations use two traversals and the original policy and value heads.
SHAPES = {
    "reference": SPECS["wide"],
    "128x4": Spec(128, 4, 384, 4, 2),
    "128x8": Spec(128, 8, 384, 4, 2),
    "128x4-400": Spec(128, 4, 400, 4, 2),
    "144x3": Spec(144, 3, 304, 4, 2),
    "160x5": Spec(160, 5, 384, 3, 2),
    "192x6": Spec(192, 6, 240, 3, 2),
    "192x3": Spec(192, 3, 512, 2, 2),
    "128x4-deep": Spec(128, 4, 192, 6, 2),
}
STEP_COUNT = 19_540


class PlainBook(_SplitFeatures, ScaledEcho):
    """Use the same split QKV and cyclic block sharing as Book."""


def construct(key, *, metal):
    if metal:
        from benchmarks.training.metal_backbone import relative

        class FastBook(PlainBook):
            _relative = staticmethod(relative)

        return FastBook(SHAPES[key])
    return PlainBook(SHAPES[key])


def trainer(key, seed=6411, steps=STEP_COUNT, *, resume=None):
    with batched_muon():
        result = Trainer("echo", seed, steps, "muon", "bf16", WARMUP, resume=resume,
                         model_factory=partial(construct, key, metal=True))
    if not (950_000 <= result.size < 1_000_000 and result.model.passes == 2):
        raise ValueError("Expected a sub-million two-pass model")
    return result


def candidates(summary):
    """Rank only the depth-preserving shapes. Require a gain in each timing round."""
    if set(summary) != set(SHAPES):
        raise ValueError("Missing shape timing")
    kept = []
    for key, spec in SHAPES.items():
        ratios = summary[key]["paired_ratios"]
        if len(ratios) < 3 or not all(0 < r < float("inf") for r in ratios):
            raise ValueError("Missing or invalid timing")
        if spec.depth == SHAPES["reference"].depth and min(ratios) >= 1.10:
            kept.append(key)
    return sorted(kept, key=lambda k: -median(summary[k]["paired_ratios"]))


def bench(source, steps, repeats, stop):
    warm = 4
    if repeats < 3 or steps < 8 or (warm+steps*repeats)*BATCH > BLOCK:
        raise ValueError("Expected at least three matched trials of eight updates within a block")
    models = {key: trainer(key) for key in SHAPES}
    mx.random.seed(6411)
    baseline = models["reference"]
    if (baseline.size != WEIGHTS
            or rev2.fingerprint(baseline.params["weights"]) != rev2.fingerprint(build("book", "echo").parameters())):
        raise ValueError("Mismatched Book reference")
    data = rev2.load_inputs(source, BLOCK, .8)
    order = np.random.default_rng([6411, 0]).permutation(BLOCK).astype(np.int32)
    mx.eval(data)

    def time_steps(name, begin, count):
        stop()
        state = models[name]
        if state.step_number != begin:
            raise ValueError("Wrong update count")
        idx = mx.array(order[begin*BATCH:(begin+count)*BATCH])
        mx.eval(idx)
        start = perf_counter()
        loss = run_steps(state, data, idx, BATCH)
        elapsed = perf_counter()-start
        if state.step_number != begin+count or not np.isfinite(loss).all():
            raise ValueError("Missing or nonfinite update")
        return dict(rate=len(idx)/elapsed, seconds=elapsed, mean=loss.mean(0).tolist())

    for key in SHAPES:
        print("Warm", key, models[key].size, time_steps(key, 0, warm), flush=True)
    rounds = []
    for i, sequence in enumerate(orders(list(SHAPES), repeats)):
        speeds = {}
        for key in sequence:
            speeds[key] = time_steps(key, warm+i*steps, steps)
            print(i, key, round(speeds[key]["rate"]), flush=True)
        rounds.append(speeds)
    table = summarize(rounds)
    shapes = {k: dict(**asdict(v), depth=v.depth, params=models[k].size) for k, v in SHAPES.items()}
    return dict(shapes=shapes, warmup=warm, steps=steps, batch=BATCH, rounds=rounds, summary=table,
                eligible=candidates(table))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    work, out = args.work.resolve(), args.out.resolve()
    if out.exists() or not out.is_relative_to(work/"v64/speed") or out.suffix != ".json":
        p.error("Choose a new JSON result under work/v64/speed")
    stop = partial(guard, work, out.parent)
    stop()
    with trainer_lock(work):
        mx.set_default_device(mx.gpu)
        mx.set_cache_limit(550*2**20)
        result = bench(check(work/"v63/scale-cache/shard000.npz", FIRST), args.steps, args.repeats, stop)
    out.parent.mkdir(parents=True, exist_ok=True)
    record = dict(source=FIRST, hardware=mx.device_info()["device_name"], code=digest(Path(__file__)),
                  mlx=mx.__version__, **result)
    save(out, record)
    print(out, digest(out), "eligible", result["eligible"], flush=True)


if __name__ == "__main__":
    main()
