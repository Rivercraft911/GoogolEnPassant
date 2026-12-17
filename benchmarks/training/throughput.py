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
    p.add_argument("--trials", nargs="+", default=["reply/adamw/fp32/256",
                   "reply/adamw/bf16/256", "reply/muon/bf16/256", "reply/muon/bf16/512",
                   "reply/muon/bf16/1024", "reply/muon/bf16/2048",
                   "pawn/muon/bf16/1024", "workspace/muon/bf16/1024",
                   "pawn-full/muon/bf16/1024"])
    args = p.parse_args()
    data = labeled(args.data)
    for case in args.trials:
        name, kind, precision, batch = case.split("/")
        result = trial(data, name, kind, precision, int(batch))
        print(json.dumps(result), flush=True)
        gc.collect()


if __name__ == "__main__":
    main()
