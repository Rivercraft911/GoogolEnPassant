"""Compare real training updates on one machine. Timings exclude data loading and warmup."""
import argparse
import gc
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from gep.training.scale_core import Trainer, run_steps
from gep.training.core import labeled


def projection_trials(data):
    """Time 8,192 positions per case in forward and reverse order."""
    from benchmarks.training.split_qkv import SplitEcho
    from gep.models.echo import EchoModel

    if len(data[0]) < 12_288:
        raise ValueError("Projection timing needs at least 12,288 positions")
    cases = [(2, False, n) for n in (256, 512, 1024)]
    cases += [(2, True, n) for n in (512, 256, 1024)]
    cases += [(1, True, 512), (1, False, 512)]
    mx.eval(data)
    for phase, jobs in enumerate((cases, reversed(cases))):
        for passes, split, batch in jobs:
            def factory():
                model = SplitEcho() if split else EchoModel()
                model.passes = passes
                return model

            name = "echo" if passes == 2 else "once"
            t = Trainer(name, 2701, 1000, warmup=128, model_factory=factory)
            start = 4 * batch
            run_steps(t, data, mx.arange(start), batch)
            mx.synchronize()
            before = time.monotonic()
            stats = run_steps(t, data, mx.arange(start, start + 8192), batch)
            mx.synchronize()
            elapsed = time.monotonic() - before
            if t.step_number != 4 + 8192 // batch:
                raise RuntimeError("Wrong number of timed updates")
            yield dict(name=name, phase=phase, batch=batch, split=split,
                       rate=8192 / elapsed, ce=float(stats[:, 0].mean()), seconds=elapsed)
            del t
            gc.collect()


def trial(data, name, kind, precision, batch, timed=24, warm=6):
    mx.clear_cache()
    mx.reset_peak_memory()
    t = Trainer(name, 701, 9780, kind, precision, warmup=32)
    order = mx.array(np.random.default_rng(701).permutation(len(data[0]))[:batch*(warm+timed)].astype(np.int32))
    if len(order) < (warm + timed) * batch:
        raise ValueError("Archive too small")
    mx.eval(data, order)
    run_steps(t, data, order[:warm*batch], batch)
    before = time.monotonic()
    stats = run_steps(t, data, order[warm*batch:], batch)
    elapsed = time.monotonic() - before
    if t.step_number != timed + warm:
        raise RuntimeError("Optimizer counter mismatch")
    return dict(name=name, params=t.size, optimizer=kind, precision=precision,
                batch=batch, steps=timed, warm=warm, seconds=round(elapsed, 4),
                positions_s=round(timed * batch / elapsed),
                peak_gib=round(mx.get_peak_memory() / (2**30), 3),
                last_policy_loss=round(float(stats[-1, 0]), 5))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--compare-projections", action="store_true",
                      help="Time original and split attention with one and two passes")
    mode.add_argument("--trials", nargs="+", default=["reply/adamw/fp32/256",
                   "reply/adamw/bf16/256", "reply/muon/bf16/256", "reply/muon/bf16/512",
                   "reply/muon/bf16/1024", "reply/muon/bf16/2048",
                   "pawn/muon/bf16/1024", "workspace/muon/bf16/1024",
                   "pawn-full/muon/bf16/1024"])
    args = p.parse_args()
    if args.compare_projections:
        mx.set_cache_limit(1400 * 2**20)
    data = labeled(args.data)
    if args.compare_projections:
        for result in projection_trials(data):
            print(json.dumps(result), flush=True)
        return
    for case in args.trials:
        name, kind, precision, batch = case.split("/")
        result = trial(data, name, kind, precision, int(batch))
        print(json.dumps(result), flush=True)
        gc.collect()


if __name__ == "__main__":
    main()
