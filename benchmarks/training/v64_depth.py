"""Compare training a third Echo traversal throughout or only during decay."""

import argparse
from functools import partial
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.evaluation import v64_endpoints as dev
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.training import rev2, rev2_prefix, rev2_scale_pair
from benchmarks.training import v64_growth as phases, v64_scale as scale
from benchmarks.training.rev2_confirm import trainer_lock


ARMS = ("full", "late")
SEED = 6411


def inputs(work):
    folder, _ = scale.stages(work/"v64/scale", SEED, 10)
    control = dev.finished(work, folder)
    request = read(folder/"request.json")
    cursor = read(folder/"progress.json")
    spec, curve = cursor["spec"], cursor["curve"]
    if (request["code"] != scale.trainer_hashes() or spec["variant"] != "echo"
            or spec["params"] != scale.WEIGHTS or spec["passes"] != 2 or spec["blend"] != .8
            or spec["steps"] != 19540 or spec["warmup"] != scale.WARMUP or spec["batch"] != scale.BATCH
            or spec["prefix_blocks"] != 15 or spec["numpy"] != np.__version__
            or spec["mlx"] != mx.__version__ or control.seed != SEED or curve != control.row["curve"]
            or any(control.row.get(k) != v for k, v in spec.items())):
        raise ValueError("Different control, schedule or software")
    rev2_prefix.validate(folder, spec, curve, [])
    study = dict(seed=SEED, control=control.identity(), progress=digest(folder/"progress.json"),
                 trainer=scale.trainer_hashes(), script=digest(Path(__file__)),
                 blocks=digest(Path(phases.__file__)), hardware=request["hardware"])
    return control, spec, study


def schedule(source, arm):
    if (arm not in ARMS or source["variant"] != "echo" or source["passes"] != 2
            or rev2_prefix._split(source) != source["prefix_blocks"]):
        raise ValueError("Unexpected two-pass schedule or start of decay")
    spec = source.copy()
    split = spec.pop("prefix_blocks")
    return dict(spec, arm=arm, variant="repeat", passes=3, two_pass_blocks=split if arm == "late" else 0)


def check_curve(spec, curve, control):
    rev2_prefix._cursor(spec, curve, lambda: None)
    split = spec["two_pass_blocks"]
    first = [dict(r, passes=2) for r in control[:split]]
    if (curve[:split] != first or any(r["passes"] != 3 for r in curve[split:])
            or any(a["order"] != b["order"] for a, b in zip(curve, control[:len(curve)], strict=True))
            or any(not np.isfinite(r["mean_batch_loss"]).all() or r["train_s"] <= 0 for r in curve)):
        raise ValueError("Different depth, prefix, order or invalid training history")


def fit(manifest, out, spec, folder, control, stop):
    train(manifest, out, spec, folder, control, stop, spec["two_pass_blocks"], check_curve)


def train(manifest, out, spec, folder, control, stop, split, validate, *, policy=None):
    """Train an isolated alternative with the same two-pass prefix and original block order."""
    stop()
    out.mkdir(parents=True, exist_ok=True)
    save(out/"request.json", spec)
    cursor = out/"progress.json"
    curve = [dict(r, passes=2) for r in control[:split]]
    start = None
    if split:
        start = rev2.checked(folder/"prefix.safetensors", curve[-1]["prefix_state_sha256"])
    if cursor.exists():
        saved = read(cursor)
        curve = saved["curve"]
        if (saved["spec"] != spec or len(curve) <= split
                or saved["state"] != f"state-{(len(curve)-1)%2}.safetensors"):
            raise ValueError("Mismatched schedule on restart")
        start = rev2.checked(out/saved["state"], saved["sha256"])
    if curve:
        validate(spec, curve, control)
    name = spec["variant"]
    trainer = rev2.Trainer(name, spec["seed"], spec["steps"], "muon", "bf16", spec["warmup"],
                           model_factory=partial(rev2.build, "book", name), resume=start)
    if trainer.model.passes != spec["passes"] or trainer.size != spec["params"]:
        raise ValueError("Different model")
    if start:
        rev2_prefix.restore(trainer, curve[-1])
    elif rev2.fingerprint(trainer.params["weights"], common=True) != spec["init"]:
        raise ValueError("Changed initialization")
    live = scale.Progress(out, spec["positions"], spec["seed"])
    phases.train_blocks(manifest, out, spec, spec["passes"], len(spec["shards"]), trainer, curve,
                        live, stop, policy=policy)
    stop()
    validate(spec, curve, control)
    phases.export(out, spec, trainer, curve)
    live.phase("finished")


def run(work, arms):
    root = work/"v64/depth"/str(SEED)
    stop = partial(scale.guard, work, root)
    stop()
    control, source, study = inputs(work)
    if study["hardware"] != mx.device_info().get("device_name"):
        raise ValueError("Different hardware from the control")
    cache = work/"v63/scale-cache"
    rev2_scale_pair.verify_inputs(cache, control.sources["manifest"], scale.INDEX,
                                 control.sources["verification"], "metal", stop, blocks=20)
    root.mkdir(exist_ok=True, parents=True)
    save(root/"study.json", study)
    for arm in arms:
        fit(cache/"manifest20.json", root/arm, schedule(source, arm), control.weights.parent,
            control.row["curve"], stop)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    work = args.work.resolve()
    if len(set(args.arms)) != len(args.arms):
        p.error("Repeated model")
    print("10M three-pass Book", args.arms, "seed", SEED, flush=True)
    if args.execute:
        with trainer_lock(work):
            mx.set_default_device(mx.gpu)
            mx.set_cache_limit(550*2**20)
            run(work, args.arms)


if __name__ == "__main__":
    main()
