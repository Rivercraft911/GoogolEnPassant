"""Finish ordinary six-head Book at 12M from the 7.5M pre-decay state."""
import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import v64_endpoints as dev
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting.rev2_endpoints import finished
from benchmarks.training import rev2, rev2_prefix, v64_depth as depth, v64_scale as scale
from benchmarks.training.rev2_confirm import trainer_lock


ROWS = 12_000_000
SPLIT = 15


def schedule(source, shards, parent):
    if (len(shards) != 24 or any(p["rows"] != scale.BLOCK for p in shards) or source["steps"] != 19540
            or source["shards"] != shards[:20] or len({p["sha256"] for p in shards}) != len(shards)):
        raise ValueError("Expected 10M followed by four fresh blocks")
    spec = dict(source, shards=shards, positions=ROWS, steps=24*977)
    prior = rev2_prefix.prepare(spec, parent, lambda: None)
    if (len(prior) != SPLIT or spec["prefix_blocks"] != 18 or spec["share_from"]["steps"] != 14655
            or spec["share_from"]["positions"] != 7_500_000):
        raise ValueError("Unexpected split or cooldown")
    return spec, prior


def inputs(work):
    control, source, recipe = depth.inputs(work)
    donor = dev.finished(work, scale.stages(work/"v64/scale", depth.SEED, 30)[0])
    manifest = check(work/"v63/scale-cache/manifest60.json", donor.sources["manifest"])
    shards, panel = rev2.select(manifest, ROWS)
    spec, prior = schedule(source, shards, control.weights.parent)
    if (shards != donor.row["shards"][:24] or panel != source["dev_sha256"]
            or prior != donor.row["curve"][:SPLIT] or donor.seed != control.seed
            or donor.row["init"] != control.row["init"]):
        raise ValueError("Different 30M labels, panel, seed or shared history")
    plan = dict(source=recipe, donor=donor.identity(), script=digest(Path(__file__)), spec=spec)
    return control, donor, plan, manifest


def player(out, control, donor, plan, *, publish=False):
    spec = plan["spec"]
    row = read(out/"model.json")
    cursor = read(out/"progress.json")
    curve = row["curve"]
    if (read(out/"request.json") != plan or cursor["spec"] != spec or cursor["curve"] != curve
            or not spec.items() <= row.items() or cursor["state"] != "state-1.safetensors"
            or len(curve) != 24 or row["train_s"] != sum(r["train_s"] for r in curve)
            or any(not 0 < r["train_s"] < np.inf or not np.isfinite(r["mean_batch_loss"]).all()
                   or r["order"] != s["order"] for r, s in zip(curve, donor.row["curve"][:24], strict=True))):
        raise ValueError("Different 12M training order or completion record")
    check(out/cursor["state"], cursor["sha256"])
    rev2_prefix.validate(out, spec, curve, control.row["curve"][:SPLIT])
    pin = dict(metadata=digest(out/"model.json"), seed=depth.SEED, weights=row["weights_sha256"])
    path = finished(out, "book", 12, pin, spec["shards"])
    receipt = dict(model=pin["metadata"], request=digest(out/"request.json"), new_visits=(24-SPLIT)*scale.BLOCK,
                   train_s=sum(r["train_s"] for r in curve[SPLIT:]))
    if publish:
        save(out/"completed.json", receipt)
    if receipt != read(out/"completed.json"):
        raise ValueError("Different incremental cost")
    return dev.Fit(path, row, dict(metadata=pin["metadata"], completion=digest(out/"completed.json"),
                                   manifest=donor.sources["manifest"], verification=donor.sources["verification"]))


def run(work):
    out = work / "v64/budget" / str(depth.SEED) / "fresh"
    stop = lambda: scale.guard(work, out)
    stop()
    control, donor, plan, manifest = inputs(work)
    if mx.default_device() != mx.gpu or mx.device_info().get("device_name") != plan["source"]["hardware"]:
        raise ValueError("Expected the original local GPU")
    out.mkdir(parents=True, exist_ok=True)
    save(out/"request.json", plan)
    if (out/"completed.json").exists():
        return player(out, control, donor, plan)
    live = scale.Progress(out, ROWS, depth.SEED)
    live.phase("audit")
    for part in plan["spec"]["shards"]:
        stop()
        check(manifest.parent/part["file"], part["sha256"])
    live.phase("training")
    rev2.fit(manifest, manifest.parent/"dev.npz", out, size="book", variant="echo",
             seed=depth.SEED, positions=ROWS, blend=.8, batch=scale.BATCH, warmup=scale.WARMUP,
             share_plateau=True, share_from=control.weights.parent, check=stop, on_batch=live.batch)
    stop()
    trained = player(out, control, donor, plan, publish=True)
    live.phase("finished")
    return trained


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    if args.execute:
        with trainer_lock(work):
            mx.set_default_device(mx.gpu)
            mx.set_cache_limit(550*2**20)
            print(run(work).identity())
    else:
        print("Add --execute for 4.5M more training visits on the ordinary 12M schedule")
