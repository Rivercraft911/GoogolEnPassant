"""Apply the validated 10M late third pass recipe to the last quarter of 60M Book."""

import argparse
from functools import partial
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.evaluation import v64_endpoints as dev
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.training import rev2, rev2_prefix, rev2_scale_pair, v64_depth as depth, v64_scale as scale
from benchmarks.training.rev2_confirm import trainer_lock
from gep.training.scale_core import make_optimizer

SEED, BLOCKS, CUT = 6411, 120, 90


def schedule(control, source):
    spec = depth.schedule(source, "late")
    if (source["seed"] != SEED or source["steps"] != BLOCKS*977 or spec["two_pass_blocks"] != CUT
            or source["params"] != scale.WEIGHTS or source["warmup"] != scale.WARMUP
            or source["batch"] != scale.BATCH or source["positions"] != BLOCKS*scale.BLOCK
            or source["precision"] != "bf16" or source["blend"] != .8 or source["optimizer"] != "muon"
            or len(source["shards"]) != BLOCKS or any(p["rows"] != scale.BLOCK for p in source["shards"])
            or any(control.row.get(k) != v for k, v in source.items())):
        raise ValueError("Expected the ordinary 60M schedule")
    boundary = control.row["curve"][CUT-1]
    if boundary["positions"] != CUT*scale.BLOCK or boundary["step"] != CUT*977:
        raise ValueError("Missing 45M boundary")
    # The control inherited 22.5M. This fit inherits 45M directly from the control.
    spec["share_from"] = dict(model_sha256=control.sources["metadata"],
                              state_sha256=boundary["prefix_state_sha256"],
                              positions=boundary["positions"], steps=boundary["step"])
    return spec


def inputs(work):
    base = work/"v64/scale"
    main = [dev.finished(work, scale.stages(base, SEED, n)[0]) for n in (10, 30, 60)]
    control = dev.cohort(main[-1], main[:-1])[60]
    parent = control.weights.parent
    request, progress = (read(parent/name) for name in ("request.json", "progress.json"))
    source, curve = progress["spec"], progress["curve"]
    if (request["code"] != scale.trainer_hashes() or request["selection"] != scale.INDEX
            or source["mlx"] != mx.__version__ or source["numpy"] != np.__version__
            or control.row["curve"] != curve or source["init"] != main[0].row["init"]):
        raise ValueError("Different software, controls or training selection")
    rev2_prefix.validate(parent, source, curve, main[1].row["curve"][:45])
    spec = schedule(control, source)
    study = dict(control=control.identity(), progress=digest(parent/"progress.json"),
                 seed=SEED, recipe=digest(Path(depth.__file__)), trainer=request["code"],
                 blocks=digest(Path(depth.phases.__file__)), script=digest(Path(__file__)),
                 hardware=request["hardware"], split=spec["share_from"])
    return control, spec, study


def rehearsal(control, spec):
    """Load the real state with the three-pass trainer, without taking any update."""
    step = control.row["curve"][CUT-1]
    state = rev2.checked(control.weights.parent/"prefix.safetensors", spec["share_from"]["state_sha256"])
    with mx.stream(mx.cpu):
        trainer = rev2.Trainer("repeat", SEED, spec["steps"], "muon", "bf16", spec["warmup"],
                               model_factory=partial(rev2.build, "book", "repeat"), resume=state)
        rev2_prefix.restore(trainer, step)
        if trainer.model.passes != 3 or trainer.size != spec["params"]:
            raise ValueError("Different model after restore")
        config = control.row
        reference = make_optimizer(config["optimizer"], config["steps"], config["warmup"])
        steps = mx.arange(trainer.step_number, config["steps"], dtype=mx.uint64)
        for actual, expected in zip(trainer.opt.optimizers, reference.optimizers, strict=True):
            a = np.asarray(actual._schedulers["learning_rate"](steps))
            b = np.asarray(expected._schedulers["learning_rate"](steps))
            if (not np.array_equal(a, b) or np.any(np.diff(a) >= 0) or not np.isfinite(a).all()
                    or a.shape != (29_310,)):
                raise ValueError("Different rates on the 60M decay")
        return dict(step=trainer.step_number, passes=trainer.model.passes, weights=trainer.size)


def run(work):
    root = work/"v64/late"/str(SEED)
    stop = partial(scale.guard, work, root)
    stop()
    control, spec, study = inputs(work)
    if mx.device_info().get("device_name") != study["hardware"]:
        raise ValueError("Expected the original Mac")
    cache = work/"v63/scale-cache"
    rev2_scale_pair.verify_inputs(cache, control.sources["manifest"], scale.INDEX,
                                 control.sources["verification"], "metal", stop, blocks=BLOCKS)
    root.mkdir(exist_ok=True, parents=True)
    save(root/"study.json", study)
    depth.fit(cache/"manifest120.json", root/"late", spec, control.weights.parent,
              control.row["curve"], stop)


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
            run(work)
    else:
        mx.set_default_device(mx.cpu)
        control, spec, _ = inputs(work)
        print(rehearsal(control, spec))
