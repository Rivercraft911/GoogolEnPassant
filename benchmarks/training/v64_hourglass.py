"""Time the two regional networks with both full-resolution controls."""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_matches import digest, save
from benchmarks.models import v64_hourglass as hg
from benchmarks.training import rev2, v64_shapes as shapes
from benchmarks.training.rev2_batched_muon import batched_muon
from benchmarks.training.rev2_confirm import trainer_lock
from benchmarks.training.v64_scale import BATCH, BLOCK, FIRST, WARMUP, guard
from benchmarks.training.v64_speed import orders, summarize
from gep.training.scale_core import Trainer


REGIONAL = {"inner1": 1, "inner2": 2}
PARAMS = {"reference": 982214, "128x4": 965430, "inner1": 976390, "inner2": 976390}


def trainer(key, seed=6411, steps=shapes.STEP_COUNT, *, resume=None):
    if key not in REGIONAL:
        return shapes.trainer(key, seed, steps, resume=resume)
    with batched_muon():
        return Trainer("echo", seed, steps, "muon", "bf16", WARMUP, resume=resume,
                       model_factory=partial(hg.build, REGIONAL[key], metal=True))


def gate(rounds):
    if len(rounds) != 3 or any(set(r) != set(PARAMS) or
                              any(not 0 < d["rate"] < float("inf") for d in r.values()) for r in rounds):
        raise ValueError("Need three paired timing rounds")
    ratios = {k: [r[k]["rate"]/r["128x4"]["rate"] for r in rounds] for k in PARAMS}
    selected = next((k for k in ("inner2", "inner1") if min(ratios[k]) >= 1.10), None)
    return dict(relative_to_128=ratios, selected=selected)


def bench(source, stop):
    students = {k: trainer(k) for k in PARAMS}
    for key, student in students.items():
        mx.random.seed(6411)
        plain = hg.build(REGIONAL[key]) if key in REGIONAL else shapes.construct(key, metal=False)
        if (student.size != PARAMS[key] or student.model.passes != 2
                or rev2.fingerprint(plain.parameters()) != rev2.fingerprint(student.params["weights"])):
            raise ValueError("Inconsistent initial model")
    data = rev2.load_inputs(source, BLOCK, .8)
    mx.eval(data)
    order = np.random.default_rng([6411, 0]).permutation(BLOCK).astype(np.int32)

    def measure(key, start, count):
        stop()
        t = students[key]
        indices = mx.array(order[start*BATCH:(start+count)*BATCH])
        mx.eval(indices)
        if t.step_number != start:
            raise ValueError("Different start")
        now = perf_counter()
        loss = rev2.run_steps(t, data, indices, BATCH)
        seconds = perf_counter()-now
        if t.step_number != start+count or not np.isfinite(loss).all():
            raise ValueError("Missing or invalid update")
        print(key, start, round(len(indices)/seconds), "boards/s", flush=True)
        return dict(rate=len(indices)/seconds, seconds=seconds, mean=loss.mean(0).tolist())

    for k in students:
        measure(k, 0, 4)
    rounds = [{k: measure(k, 4+12*i, 12) for k in sequence}
              for i, sequence in enumerate(orders(list(PARAMS), 3))]
    return dict(params=PARAMS, warmup=4, steps=12, batch=BATCH, rounds=rounds, summary=summarize(rounds),
                **gate(rounds))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    args = p.parse_args()
    work = args.work.resolve()
    out = work/"v64/speed/hourglass.json"
    if out.exists():
        raise FileExistsError(out)
    stop = partial(guard, work, out.parent)
    stop()
    with trainer_lock(work):
        mx.set_default_device(mx.gpu)
        mx.set_cache_limit(550*2**20)
        result = bench(check(work/"v63/scale-cache/shard000.npz", FIRST), stop)
    out.parent.mkdir(parents=True, exist_ok=True)
    record = dict(source=FIRST, hardware=mx.device_info()["device_name"], code=digest(Path(__file__)),
                  model=digest(Path(hg.__file__)), mlx=mx.__version__, **result)
    save(out, record)
    print(out, digest(out), result["selected"], flush=True)


if __name__ == "__main__":
    main()
