"""Fit the locked Book shape comparisons from scratch on four verified blocks."""

import argparse
import hashlib
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import monotonic

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.evaluation.v64_endpoints import finished
from benchmarks.training import (metal_backbone, rev2, rev2_batched_muon, rev2_prefix,
                                  v64_scale as base, v64_shapes as shapes)
from benchmarks.training.rev2_confirm import trainer_lock
from benchmarks.training import v64_hourglass as regional
from gep.models.backbone import count_params
from gep.training.core import save_json


TIMING = "b2cfabf181403ec85cf28ad144d309c605d97dc40844dbb0c417875aac1df325"
REGIONS = "6020853b3280d91cf55b5b2ef29293026754e39b1b3300002e66f0c1eb5dc8fd"
SEED = 6411
FULL = ("reference", "128x4", "144x3", "192x3")
INNER = "inner2"
KEYS = FULL + (INNER,)
N = 4


def shape(key):
    if key == INNER:
        return dict(**asdict(regional.hg.SPEC), regions=16, inner_repeats=regional.REGIONAL[key])
    return asdict(shapes.SHAPES[key])


def construct(key):
    if key == INNER:
        return regional.hg.build(regional.REGIONAL[key])
    return shapes.construct(key, metal=False)


def protocol(work):
    timing = read(check(work/"v64/speed/shapes.json", TIMING))
    if (shapes.candidates(timing["summary"])[0] != KEYS[1] or timing["code"] != digest(Path(shapes.__file__))
            or timing["source"] != base.FIRST or timing["mlx"] != mx.__version__):
        raise ValueError("Changed timing experiment")
    control = finished(work, base.stages(work/"v64/scale", SEED, 10)[0])
    trial = read(check(work/"v64/speed/hourglass.json", REGIONS))
    if (trial["code"] != digest(Path(regional.__file__)) or trial["model"] != digest(Path(regional.hg.__file__))
            or regional.gate(trial["rounds"])["selected"] != INNER or trial["selected"] != INNER
            or any(trial[k] != timing[k] for k in ("hardware", "mlx", "source"))):
        raise ValueError("Changed regional test")
    extra = [rev2_batched_muon, metal_backbone, shapes, regional, regional.hg]
    if read(control.weights.parent/"request.json")["code"] != base.trainer_hashes():
        raise ValueError("Changed underlying trainer")
    inputs = work/"v63/scale-cache"
    plan = check(inputs/"manifest20.json", control.sources["manifest"])
    shards, panel = rev2.select(plan, N*base.BLOCK)
    if (shards != control.row["shards"][:N] or panel != control.row["dev_sha256"]
            or any(timing["shapes"][k]["depth"] != shapes.SHAPES[k].depth for k in FULL)):
        raise ValueError("Mismatched design")
    design = dict(seed=SEED, keys=list(KEYS), snapshots=TIMING, regional=REGIONS, source=control.identity(),
                  init=control.row["init"], script=digest(Path(__file__)),
                  code={**base.trainer_hashes(), **{m.__name__: digest(Path(m.__file__)) for m in extra}},
                  hardware=timing["hardware"], mlx=mx.__version__, numpy=np.__version__)
    return design, shards, {**timing["shapes"], INNER: dict(**shape(INNER), params=trial["params"][INNER])}


def setup(key, shards, params, batch=base.BATCH):
    n = sum(s["rows"] for s in shards)
    steps = sum((s["rows"]+batch-1)//batch for s in shards)
    if (key not in KEYS or len(shards) != N or not 950000 <= params <= 999999
            or any(not 0 < s["rows"] for s in shards)):
        raise ValueError("Invalid shape or block count")
    return dict(inference="geometry", size="book", variant=key, shape=shape(key),
                passes=2, params=params, positions=n, steps=steps, seed=SEED, blend=.8, shards=shards,
                batch=batch, warmup=base.WARMUP, precision="bf16", optimizer="batched_muon", bias="metal")


def load(path):
    meta = read(path.with_suffix(".json"))
    key = meta["variant"]
    if (key not in KEYS or meta["inference"] != "geometry" or meta["shape"] != shape(key)
            or path.suffix != ".safetensors" or meta["passes"] != 2):
        raise ValueError("Unexpected shape or inference record")
    check(path, meta["weights_sha256"])
    model = construct(key)
    if count_params(model) != meta["params"]:
        raise ValueError("Wrong model size")
    model.load_weights(str(path), strict=True)
    model.eval()
    return model


def verify(spec, row):
    curve = row["curve"]
    if (not spec.items() <= row.items() or len(curve) != len(spec["shards"])
            or curve[-1]["positions"] != spec["positions"] or curve[-1]["step"] != spec["steps"]
            or not all(0 < r["train_s"] < float("inf") for r in curve)
            or sum(r["train_s"] for r in curve) != row["train_s"]):
        raise ValueError("Unfinished or different geometry schedule")
    rev2_prefix._cursor(spec, curve, lambda: None)


def train(cache, out, spec, init, stop, *, build=regional.trainer):
    """Bindings include parameters, both optimizer states and exact permutation on restart."""
    out.mkdir(parents=True, exist_ok=True)
    save(out/"request.json", spec)
    cursor = out/"progress.json"
    resume, curve = None, []
    if cursor.exists():
        old = read(cursor)
        curve = old["curve"]
        if old["spec"] != spec or old["state"] != f"state-{(len(curve)-1)%2}.safetensors":
            raise ValueError("Wrong restart cursor")
        rev2_prefix._cursor(spec, curve, stop)
        resume = check(out/old["state"], old["sha256"])
    trainer = build(spec["variant"], spec["seed"], spec["steps"], resume=resume)
    if trainer.size != spec["params"] or trainer.model.passes != spec["passes"]:
        raise ValueError("Changed network")
    if resume:
        rev2_prefix.restore(trainer, curve[-1])
    elif init and rev2.fingerprint(trainer.params["weights"]) != init:
        raise ValueError("Mismatched control initialization")
    live = base.Progress(out, spec["positions"], spec["seed"])
    live.phase("training")
    for i in range(len(curve), len(spec["shards"])):
        stop()
        part = spec["shards"][i]
        n = part["rows"]
        before = curve[-1]["positions"] if curve else 0
        path = check(cache/part["file"], part["sha256"])
        x = rev2.load_inputs(path, n, spec["blend"])
        ids = mx.array(np.random.default_rng([spec["seed"], i]).permutation(n).astype(np.int32))
        mx.eval(x, ids)
        start = monotonic()
        def tick(step, end, loss):
            stop()
            live.batch(before, end, monotonic()-start)
        loss = rev2.run_steps(trainer, x, ids, spec["batch"], callback=tick)
        elapsed = monotonic()-start
        order = rev2_prefix._order_hash(spec, i)
        if (order != hashlib.sha256(np.asarray(ids).tobytes()).hexdigest()
                or not np.isfinite(loss).all() or len(loss) != (n+spec["batch"]-1)//spec["batch"]):
            raise ValueError("Order or training checks failed")
        del x, ids
        state = out/f"state-{i%2}.safetensors"
        trainer.save(state)
        curve.append(dict(step=trainer.step_number, positions=before+n, train_s=elapsed, order=order,
                          mean_batch_loss=loss.mean(0).tolist(), tensors_sha256=rev2_prefix._state_hash(trainer),
                          random_key=mx.random.state[0].tolist()))
        save_json(cursor, dict(spec=spec, curve=curve, state=state.name, sha256=digest(state)))
        print(out.name, before+n, round(n/elapsed), "boards/s", flush=True)
    stop()
    weights = out/"model.safetensors"
    if not weights.with_suffix(".json").exists():
        trainer.save(weights, weights_only=True)
        save(weights.with_suffix(".json"), dict(**spec, curve=curve, weights_sha256=digest(weights),
                                               train_s=sum(r["train_s"] for r in curve)))
    row = read(weights.with_suffix(".json"))
    verify(spec, row)
    if (row["curve"] != curve or rev2.fingerprint(load(weights).parameters())
            != rev2.fingerprint(trainer.params["weights"])):
        raise ValueError("Weights changed during export")
    live.phase("finished")


def run(work, keys):
    root = work/"v64/geometry"/str(SEED)
    stop = partial(base.guard, work, root)
    stop()
    design, shards, measures = protocol(work)
    if mx.device_info().get("device_name") != design["hardware"]:
        raise ValueError("Use the GPU from the timing study")
    root.mkdir(parents=True, exist_ok=True)
    save(root/"study.json", design)
    cache = work/"v63/scale-cache"
    for key in keys:
        stop()
        spec = setup(key, shards, measures[key]["params"])
        train(cache, root/key, spec, design["init"] if key == "reference" else None, stop)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--keys", choices=KEYS, nargs="+", default=list(KEYS[:2]))
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if len(set(args.keys)) != len(args.keys):
        p.error("Repeated shape")
    work = args.work.resolve()
    print("Two million visits each", args.keys, "seed", SEED, flush=True)
    if args.execute:
        with trainer_lock(work):
            mx.set_default_device(mx.gpu)
            mx.set_cache_limit(550*2**20)
            run(work, args.keys)


if __name__ == "__main__":
    main()
