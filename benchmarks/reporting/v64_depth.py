"""Verify two three-pass schedules against ordinary 10M Book on the development panels."""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.evaluation import v64_endpoints as dev
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import v64_variants as variants
from benchmarks.training import v64_depth as depth


def player(folder, spec, control, *, validate=depth.check_curve):
    load = depth.rev2.checked
    meta = folder/"model.json"
    record = read(meta)
    cursor = read(folder/"progress.json")
    curve = record["curve"]
    if (read(folder/"request.json") != spec or cursor["spec"] != spec
            or cursor["curve"] != curve or len(curve) != len(spec["shards"])
            or any(record.get(k) != v for k, v in spec.items())
            or curve[-1]["step"] != spec["steps"] or curve[-1]["positions"] != spec["positions"]
            or cursor["state"] != f"state-{(len(curve)-1)%2}.safetensors"
            or record["train_s"] != sum(r["train_s"] for r in curve)):
        raise ValueError("Different player, depth, state or training time")
    validate(spec, curve, control)
    load(folder/cursor["state"], cursor["sha256"])
    weights = load(folder/"model.safetensors", record["weights_sha256"])
    return dev.Fit(weights, record, dict(metadata=digest(meta), progress=digest(folder/"progress.json")))


def cost(record):
    curve = record["curve"]
    split = record.get("two_pass_blocks", 0)
    n = np.diff([0]+[r["positions"] for r in curve]).tolist()
    if min(n) <= 0 or split >= len(n):
        raise ValueError("Invalid training blocks")
    return dict(new_visits=sum(n[split:]), reused=sum(n[:split]),
                new_update_s=sum(r["train_s"] for r in curve[split:]),
                total_update_s=sum(r["train_s"] for r in curve), inference_passes=record["passes"],
                training_passes=sum(m*r.get("passes", 2) for m, r in zip(n, curve, strict=True)))


def run(work, arms):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    root = work/"v64/depth"/str(depth.SEED)

    def stop():
        depth.scale.guard(work, root)
        dev.guard(work)

    stop()
    control, spec, study = depth.inputs(work)
    if read(root/"study.json") != study or not arms or len(set(arms)) != len(arms):
        raise ValueError("Different depth comparison")
    fits = {"control": control}
    for arm in arms:
        fits[arm] = player(root/arm, depth.schedule(spec, arm), control.row["curve"])
    costs = {k: cost(v.row) for k, v in fits.items()}
    results = variants.evaluate(work, depth.SEED, fits, stop, "depth")
    return dict(study=digest(root/"study.json"), primary="full", costs=costs, **results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--late-only", action="store_true")
    args = p.parse_args()
    work = args.work.resolve()
    arms = ("late",) if args.late_only else depth.ARMS
    report = run(work, arms)
    tag = "late" if args.late_only else "depth"
    dest = work/f"v64/scale-eval/book-{depth.SEED}-{tag}.json"
    save(dest, report)
    print(dest, digest(dest))


if __name__ == "__main__":
    main()
