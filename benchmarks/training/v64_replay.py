"""Finish 30M visits with three data passes, sharing the ordinary Book's first 10M."""

import argparse
from functools import partial
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import v64_endpoints as dev
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.training import rev2_prefix, rev2_scale_pair as pair, v64_growth as phases
from benchmarks.training import v64_scale as scale, v64_series_log as retained
from benchmarks.training.rev2_confirm import trainer_lock


SEED = 6411
SPLIT = 20


def schedule(source):
    """Retain both optimizer schedules. Only the mapping from visit to file changes."""
    spec = source.copy()
    seq = spec["shards"]
    if (len(seq) % 3 or len({s["sha256"] for s in seq}) != len(seq)
            or len({s["rows"] for s in seq}) != 1 or spec["passes"] != 2
            or rev2_prefix._split(source) != spec.pop("prefix_blocks")):
        raise ValueError("Expected a two-pass control with distinct equal-sized shards")
    spec.pop("share_from", None)
    split = len(seq)//3
    spec["shards"] = pair.visits(seq[:split], 3)
    return dict(spec, arm="replay", shared_blocks=split, fresh_positions=spec["positions"]//3)


def inputs(work):
    folder, _ = scale.stages(work/"v64/scale", SEED, 30)
    control = dev.finished(work, folder)
    request = read(folder/"request.json")
    state, kept = retained.archive(work, SEED, 30, SPLIT)
    progress = kept["progress"]
    original = progress["spec"]
    cache = work/"v63/scale-cache"
    manifest = check(cache/"manifest60.json", control.sources["manifest"])
    plan = pair.pair(read(manifest)["shards"], "book", SEED)
    if (request["code"] != scale.trainer_hashes() or original["numpy"] != np.__version__
            or original["mlx"] != mx.__version__ or progress["curve"] != control.row["curve"][:SPLIT]
            or any(control.row.get(k) != v for k, v in original.items())
            or any(original[k] != v for k, v in plan["common"].items() if k != "snapshots")
            or plan["order_sha256"] != [r["order"] for r in control.row["curve"]]):
        raise ValueError("Different software, prefix, order or control")
    spec = schedule(original)
    if spec["shards"] != [original["shards"][i] for i in plan["arms"]["replay"]["blocks"]]:
        raise ValueError("Replay differs from the original visit plan")
    study = dict(seed=SEED, control=control.identity(), checkpoint=progress["sha256"],
                 receipt=digest(state.with_suffix(".json")), hardware=request["hardware"],
                 trainer=request["code"], script=digest(Path(__file__)), blocks=digest(Path(phases.__file__)),
                 pair=digest(Path(pair.__file__)), visits=plan["arms"])
    return control, spec, study, manifest, state


def validate(spec, curve, control):
    rev2_prefix._cursor(spec, curve, lambda: None)
    cut = spec["shared_blocks"]
    if (len(spec["shards"]) != 3*cut or spec["shards"] != pair.visits(spec["shards"][:cut], 3)
            or spec["fresh_positions"]*3 != spec["positions"] or len(control) != len(spec["shards"])
            or curve[:cut] != [dict(row, passes=2) for row in control[:cut]]
            or any(a["order"] != b["order"] for a, b in zip(curve, control[:len(curve)], strict=True))
            or any(row["passes"] != 2 or not np.isfinite(row["mean_batch_loss"]).all()
                   or not 0 < row["train_s"] < np.inf for row in curve)):
        raise ValueError("Changed replay prefix, visits, depth or order")


def fit(manifest, out, spec, control, state, stop):
    stop()
    out.mkdir(parents=True, exist_ok=True)
    save(out/"request.json", spec)
    split = spec["shared_blocks"]
    curve = [dict(row, passes=2) for row in control[:split]]
    cursor = out/"progress.json"
    if cursor.is_file():
        saved = read(cursor)
        curve = saved["curve"]
        if (saved["spec"] != spec or len(curve) <= split
                or saved["state"] != f"state-{(len(curve)-1)%2}.safetensors"):
            raise ValueError("Wrong restart state")
        state = check(out/saved["state"], saved["sha256"])
    validate(spec, curve, control)
    trainer = phases.build(spec, 2, resume=state)
    rev2_prefix.restore(trainer, curve[-1])
    live = scale.Progress(out, spec["positions"], spec["seed"])
    phases.train_blocks(manifest, out, spec, 2, len(control), trainer, curve, live, stop)
    stop()
    validate(spec, curve, control)
    phases.export(out, spec, trainer, curve)
    live.phase("finished")


def run(work):
    root = work/"v64/replay"/str(SEED)
    stop = partial(scale.guard, work, root)
    stop()
    control, spec, study, manifest, state = inputs(work)
    if study["hardware"] != mx.device_info().get("device_name"):
        raise ValueError("Different device from the original fit")
    pair.verify_inputs(manifest.parent, control.sources["manifest"], scale.INDEX,
                       control.sources["verification"], "metal", stop, blocks=60)
    root.mkdir(exist_ok=True, parents=True)
    save(root/"study.json", study)
    fit(manifest, root/"replay", spec, control.row["curve"], state, stop)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    print("30M Book visits on 10M distinct positions, seed", SEED, flush=True)
    if args.execute:
        with trainer_lock(work):
            mx.set_default_device(mx.gpu)
            mx.set_cache_limit(550*2**20)
            run(work)


if __name__ == "__main__":
    main()
