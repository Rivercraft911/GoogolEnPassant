"""Test one early board traversal followed by ordinary two-pass Book training."""

import argparse
from functools import partial
import hashlib
from pathlib import Path
from time import monotonic

import mlx.core as mx
import numpy as np

from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.training import rev2, rev2_prefix, rev2_scale_pair
from benchmarks.training.rev2_confirm import trainer_lock
from benchmarks.training.v64_scale import (BATCH, BLOCK, INDEX, WARMUP, WEIGHTS, Progress, guard,
                                            stages, trainer_hashes)
from gep.training.core import save_json


SWITCH = 12
GOALS = (20, 23)


def setup(seed, count, batch, warmup, n, manifest):
    """All schedules use the same data and model. Only the pass count and horizon vary."""
    shards, panel = rev2.select(manifest, n*count)
    if count not in GOALS or len(shards) != count or any(s["rows"] != n for s in shards):
        raise ValueError("Expected the complete 10M or 11.5M schedule")
    total = count*((n+batch-1)//batch)
    split = SWITCH*((n+batch-1)//batch)
    if split >= 3*total//4 or 3*total//4 < 2*warmup:
        raise ValueError("The shared early phase must finish before cooldown")
    return dict(inference="rev2", size="book", variant="echo", arm="one_then_two",
                passes=2, params=WEIGHTS, seed=seed, positions=count*n, steps=total, warmup=warmup,
                batch=batch, optimizer="muon", precision="bf16", mlx=mx.__version__, numpy=np.__version__,
                blend=.8, dev_sha256=panel, shards=shards, one_pass_positions=SWITCH*n)


def compatible(early, spec):
    old = early["spec"]
    fields = set(old) | set(spec)
    if (old["shards"] != spec["shards"][:len(old["shards"])] or len(early["curve"]) != SWITCH
            or any(old.get(k) != spec.get(k) for k in fields-{"steps", "positions", "shards"})
            or early["curve"][-1]["positions"] != spec["one_pass_positions"]):
        raise ValueError("Early state belongs to another model, seed or recipe")
    if old["steps"] != spec["steps"]:
        rev2_prefix.check_rates(old["steps"], spec["steps"], spec["warmup"])


def build(spec, passes, *, resume=None):
    t = rev2.Trainer("echo", spec["seed"], spec["steps"], "muon", "bf16", spec["warmup"],
                     model_factory=partial(rev2.build, "book", "echo"), resume=resume)
    if t.size != WEIGHTS or t.model.passes != 2 or passes not in (1, 2):
        raise ValueError("Mismatched model")
    # Set the loop bound before the first trace. At the transition, instantiate
    # a new full-depth trainer with the same FP32 masters and both optimizers.
    t.model.passes = passes
    return t


def check_curve(spec, curve):
    rev2_prefix._cursor(spec, curve, lambda: None)
    for i, row in enumerate(curve):
        if row["passes"] != (1 if i < SWITCH else 2):
            raise ValueError("Wrong depth in training curve")


def phase(manifest, root, spec, *, passes, stop, early=None):
    one = passes == 1
    if passes not in (1, 2) or one != (early is None):
        raise ValueError("Only the second stage must inherit the first")
    root.mkdir(parents=True, exist_ok=True)
    cursor = root/"progress.json"
    live = Progress(root, spec["positions"], spec["seed"])
    count = SWITCH if one else len(spec["shards"])
    save(root/"request.json", dict(spec=spec, phase=passes, through=count,
                                   early=None if one else digest(early/"progress.json")))
    start = None
    inherited = []
    if not one:
        origin = read(early/"progress.json")
        compatible(origin, spec)
        inherited = origin["curve"]
        start = rev2.checked(early/origin["state"], origin["sha256"])
    curve = inherited.copy()
    if cursor.exists():
        saved = read(cursor)
        curve = saved["curve"]
        if (saved["spec"] != spec or curve[:len(inherited)] != inherited or len(curve) > count
                or saved["state"] != f"state-{(len(curve)-1)%2}.safetensors"):
            raise ValueError("Mismatched restart")
        start = rev2.checked(root/saved["state"], saved["sha256"])
    stop()
    trainer = build(spec, passes, resume=start)
    if start:
        check_curve(spec, curve)
        rev2_prefix.restore(trainer, curve[-1])
    elif rev2.fingerprint(trainer.params["weights"]) != spec["init"]:
        raise ValueError("Different initial weights")
    train_blocks(manifest, root, spec, passes, count, trainer, curve, live, stop)
    check_curve(spec, curve)
    if not one:
        export(root, spec, trainer, curve)
    live.phase("finished")


def train_blocks(manifest, root, spec, passes, count, trainer, curve, live, stop, *, policy=None):
    """Run one fixed-depth phase, saving full state at every block boundary."""
    cursor = root/"progress.json"
    live.phase("training")
    for i in range(len(curve), count):
        stop()
        part = spec["shards"][i]
        n, batch = part["rows"], spec["batch"]
        before = i*n
        path = rev2.checked(manifest.parent/part["file"], part["sha256"])
        arrays = rev2.load_inputs(path, n, spec["blend"])
        if policy is not None:
            extra = policy(path, arrays)
        order = np.random.default_rng([spec["seed"], i]).permutation(n).astype(np.int32)
        ids = mx.array(order)
        mx.eval(arrays, ids)
        clock = monotonic()

        def update(step, end, loss):
            stop()
            live.batch(before, end, monotonic()-clock)

        losses = rev2.run_steps(trainer, arrays, ids, batch, callback=update)
        seconds = monotonic()-clock
        del arrays, ids
        state = root/f"state-{i%2}.safetensors"
        trainer.save(state)
        row = dict(step=trainer.step_number, positions=before+n, passes=trainer.model.passes,
                   train_s=seconds, mean_batch_loss=losses.mean(0).tolist(),
                   order=hashlib.sha256(order.tobytes()).hexdigest(),
                   random_key=mx.random.state[0].tolist(),
                   tensors_sha256=rev2_prefix._state_hash(trainer))
        if policy is not None:
            row["adjustment"] = extra
        curve.append(row)
        if (row["step"] != len(curve)*((n+batch-1)//batch)
                or row["passes"] != passes or len(losses) != (n+batch-1)//batch
                or not np.isfinite(losses).all()):
            raise ValueError("Wrong step count or depth")
        save_json(cursor, dict(spec=spec, state=state.name, sha256=digest(state), curve=curve))
        print(root.name, row["positions"], row["step"], passes, "passes", round(n/seconds), "boards/s",
              flush=True)


def export(root, spec, trainer, curve):
    """Reload the inference model and compare its weights to the trainer's FP32 masters."""
    if trainer.step_number != spec["steps"] or trainer.model.passes != spec["passes"]:
        raise ValueError("Incomplete final player")
    weights = root/"model.safetensors"
    if not (root/"model.json").exists():
        trainer.save(weights, weights_only=True)
        rev2.save_json(root/"model.json", dict(**spec, curve=curve, weights_sha256=digest(weights),
                                              train_s=sum(r["train_s"] for r in curve)))
    record = read(root/"model.json")
    player = rev2.load_model(weights)
    if (any(record.get(k) != v for k, v in spec.items()) or record["curve"] != curve
            or rev2.fingerprint(player.parameters()) != rev2.fingerprint(trainer.params["weights"])):
        raise ValueError("Changed final fit")


def run(work, seed):
    from benchmarks.evaluation.v64_endpoints import finished
    control_path, _ = stages(work/"v64/scale", seed, 10)
    long_path, _ = stages(work/"v64/scale", seed, 30)
    control = finished(work, control_path)
    long = finished(work, long_path)
    root = work/"v64/growth"/str(seed)
    stop = partial(guard, work, root)
    stop()
    cache = work/"v63/scale-cache"
    rev2_scale_pair.verify_inputs(cache, long.sources["manifest"], INDEX, long.sources["verification"],
                                  "metal", stop, blocks=60)
    plan = cache/"manifest60.json"
    specs = [setup(seed, n, BATCH, WARMUP, BLOCK, plan) for n in GOALS]
    for spec in specs:
        spec["init"] = control.row["init"]
    if (control.row["shards"] != specs[0]["shards"] or long.row["shards"][:23] != specs[1]["shards"]
            or long.row["init"] != control.row["init"]
            or read(control_path/"request.json")["code"] != trainer_hashes()):
        raise ValueError("Different main recipe or inputs")
    root.mkdir(exist_ok=True, parents=True)
    save(root/"study.json", dict(seed=seed, donor=long.identity(), control=control.identity(),
                                 script=digest(Path(__file__)), trainer=trainer_hashes(),
                                 selections=INDEX, mlx=mx.__version__))
    early = root/"early"
    phase(plan, early, specs[0], passes=1, stop=stop)
    for spec, name in zip(specs, ("matched", "extra"), strict=True):
        phase(plan, root/name, spec, passes=2, stop=stop, early=early)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=6411)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    print("One pass for 6M, two thereafter. Finish 10M and 11.5M. Seed", args.seed, flush=True)
    if args.execute:
        work = args.work.resolve()
        with trainer_lock(work):
            mx.set_default_device(mx.gpu)
            mx.set_cache_limit(550*2**20)
            run(work, args.seed)


if __name__ == "__main__":
    main()
