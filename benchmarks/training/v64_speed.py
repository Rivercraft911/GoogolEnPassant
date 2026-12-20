"""Time candidate Metal changes against the actual L1-long targets and Book update."""

import argparse
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import BLOCK, check
from benchmarks.data.teacher_cache import compiled_teacher, legal_targets
from benchmarks.evaluation.rev2_matches import L1, digest, l1_long, save
from benchmarks.models.rev2 import _Echo, build
from benchmarks.models.v64_teacher import fused, sdpa
from benchmarks.training import rev2
from benchmarks.training.rev2_batched_muon import batched_muon
from benchmarks.training.rev2_confirm import trainer_lock
from benchmarks.training.v64_scale import BATCH, FIRST, WARMUP, WEIGHTS, guard
from gep.training.scale_core import Trainer, run_steps


def differences(reference, other):
    if (reference.ndim != 2 or reference.shape != other.shape or other.dtype != np.float32
            or not np.isfinite(other).all()):
        raise ValueError("Incompatible targets")
    absolute = np.abs(other - reference)
    return dict(exact=other.tobytes() == reference.tobytes(), max_abs=float(absolute.max()),
                mean_tv=float(.5*absolute.sum(1).mean()),
                flips=int(np.sum(other.argmax(1) != reference.argmax(1))))


def summarize(rounds):
    if not rounds or any(set(r) != set(rounds[0]) for r in rounds):
        raise ValueError("Need complete paired runs")
    report = {}
    for name in rounds[0]:
        speeds = [row[name]["rate"] for row in rounds]
        ratios = [s/r["reference"]["rate"] for r, s in zip(rounds, speeds, strict=True)]
        report[name] = dict(rate=median(speeds), gain=median(ratios),
                            faster=sum(r > 1 for r in ratios), paired_ratios=ratios)
    return report


def orders(names, count):
    # Balance order and avoid putting one candidate first in every round.
    for i in range(count):
        offset = i * len(names) // count
        scheduled = names[offset:] + names[:offset]
        yield scheduled if i % 2 == 0 else scheduled[::-1]


def label_variants(small):
    variants = dict(reference=(None, 64))
    if small:
        variants.update({f"batch{n}": (None, n) for n in (16, 24, 32, 48)})
    else:
        variants.update(batch128=(None, 128), batch256=(None, 256), batch512=(None, 512),
                        sdpa128=(sdpa, 128), fused64=(fused, 64), fused128=(fused, 128))
    return variants


def labels(weights, source, batches, repeats, stop, *, small=False):
    variants = label_variants(small)
    mx.set_cache_limit(550 * 2**20)
    models = {method: compiled_teacher(l1_long(weights, square_logits=True, attention=method))
              for method in dict.fromkeys(method for method, _ in variants.values())}
    size = 512*batches
    with np.load(source, allow_pickle=False) as data:
        ids = np.random.default_rng(6411).choice(BLOCK, size*(repeats+1), replace=False)
        subset = {key: data[key][ids] for key in ("x", "aux", "m", "count", "teacher")}

    def infer(name, i, n):
        stop()
        method, batch = variants[name]
        rows = {k: v[i*size:i*size+n] for k, v in subset.items()}
        mx.reset_peak_memory()
        start = perf_counter()
        out = legal_targets(models[method], rows, batch=batch, check=stop)
        seconds = perf_counter() - start
        return dict(rate=n/seconds, seconds=seconds, peak=mx.get_peak_memory(),
                    **differences(rows["teacher"], out))

    for name in variants:
        print("Warm", name, infer(name, repeats, 512), flush=True)
    rounds = []
    for i, ordered in enumerate(orders(list(variants), repeats)):
        trial = {}
        for name in ordered:
            trial[name] = infer(name, i, size)
            print(i, name, trial[name], flush=True)
        rounds.append(trial)
    return dict(rows=size, rounds=rounds, summary=summarize(rounds))


def updates(source, batches, repeats, stop):
    from benchmarks.training.metal_backbone import relative

    class MetalBook(_Echo):
        _relative = staticmethod(relative)

    data = rev2.load_inputs(source, BLOCK, .8)
    mx.eval(data)
    order = np.random.default_rng([6411, 0]).permutation(BLOCK).astype(np.int32)
    base = partial(build, "book", "echo")
    accelerated = partial(MetalBook, "book")
    variants = dict(reference=(base, False, 8), repeat=(base, False, 8), grouped=(base, True, 8),
                    diagonal=(accelerated, False, 8), both=(accelerated, True, 8),
                    stream=(base, False, 32))
    models = {}
    for name, (factory, group, _) in variants.items():
        with batched_muon() if group else nullcontext():
            trainer = Trainer("echo", 6411, 19540, "muon", "bf16", WARMUP, model_factory=factory)
        if trainer.size != WEIGHTS:
            raise ValueError("Parameter count changed")
        models[name] = trainer
    if len({rev2.fingerprint(t.params) for t in models.values()}) != 1:
        raise ValueError("Initial weights differ")

    def train(name, start, steps):
        stop()
        idx = mx.array(order[start*BATCH:(start+steps)*BATCH])
        mx.eval(idx)
        trainer = models[name]
        if trainer.step_number != start:
            raise ValueError("Optimizer steps diverged")
        mx.reset_peak_memory()
        begin = perf_counter()
        losses = run_steps(trainer, data, idx, BATCH, sync_every=variants[name][2])
        seconds = perf_counter() - begin
        return dict(rate=len(idx)/seconds, seconds=seconds, peak=mx.get_peak_memory(),
                    mean=losses.mean(0).tolist(), tensors=rev2.fingerprint([trainer.params, trainer.opt.state]))

    warmup = 4
    for name in variants:
        print("Warm", name, train(name, 0, warmup), flush=True)
    rounds = []
    for i, ordered in enumerate(orders(list(variants), repeats)):
        trial = {}
        for name in ordered:
            trial[name] = train(name, warmup+i*batches, batches)
            print(i, name, trial[name], flush=True)
        rounds.append(trial)
    from mlx.utils import tree_flatten
    def flat(t):
        return np.concatenate([np.asarray(x).ravel() for _, x in sorted(tree_flatten(t.params))])
    w = flat(models["reference"])
    radius = np.linalg.norm(w)
    deltas = {name: float(np.linalg.norm(flat(t)-w)/radius) for name, t in models.items()}
    return dict(rows=BATCH*batches, warmup=warmup, rounds=rounds,
                relative_weight_errors=deltas, summary=summarize(rounds))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["labels", "small", "updates"])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batches", type=int, default=16, help="Groups of 512 rows per trial")
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if (args.batches < 1 or args.repeats < 1 or args.batches*(args.repeats+1)*512 > BLOCK
            or (4 + args.batches*args.repeats)*BATCH > BLOCK):
        p.error("Positive counts fitting a single data block are required")
    work = args.work.resolve()
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    source = check(work/"v63/scale-cache/shard000.npz", FIRST)
    stop = partial(guard, work, out.parent)
    stop()
    with trainer_lock(work):
        mx.set_default_device(mx.gpu)
        if args.task in ("labels", "small"):
            weights = check(work/"v23/kilroy/weights.safetensors", L1)
            run = labels(weights, source, args.batches, args.repeats, stop, small=args.task == "small")
        else:
            run = updates(source, args.batches, args.repeats, stop)
        record = dict(task=args.task, hardware=mx.device_info().get("device_name"),
                      mlx=mx.__version__, source=FIRST, teacher=L1, code=digest(Path(__file__)),
                      **run)
        save(out, record)
        print(record["summary"], flush=True)


if __name__ == "__main__":
    main()
