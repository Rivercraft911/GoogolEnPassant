"""Replicate the 12-head Book comparison and test it on the ordinary 10M schedule."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.training import (rev2, rev2_prefix, v64_depth as depth, v64_geometry as geo,
                                  v64_growth as loop, v64_heads as heads, v64_shapes as shapes)
from benchmarks.training.rev2_confirm import trainer_lock
from gep.models.backbone import count_params


SCREEN = "1bc50026c0dad9bc9d66d9b6e69fffd8c8c4cbfb6fac43f5ad2fbd1cc06048b1"
REPEAT = 6412
ARMS = ("six", "twelve", "long")
SHAPES = {6: shapes.SHAPES["reference"], 12: heads.SPECS[heads.OPTIONAL]}
PARAMETERS = {6: geo.base.WEIGHTS, 12: heads.PARAMS[heads.OPTIONAL]}


def protocol(work):
    control, spec, source = depth.inputs(work)
    previous, blocks, _ = heads.protocol(work)
    root = work / "v64/heads" / str(geo.SEED)
    screen = read(check(root / "extended.json", SCREEN))
    check(Path(__file__).parents[1] / "results/v64-heads-extended.json", SCREEN)
    if (previous != read(root / "study.json") or screen["study"] != digest(root / "study.json")
            or blocks != spec["shards"][:4] or control.sources["manifest"] != previous["source"]["manifest"]):
        raise ValueError("Different discovery study or training inputs")
    manifest = check(work / "v63/scale-cache/manifest20.json", control.sources["manifest"])
    shards, panel = rev2.select(manifest, 10_000_000)
    if (spec["shards"] != shards or panel != spec["dev_sha256"] or len(shards) != 20
            or any(r["rows"] != geo.base.BLOCK for r in shards)):
        raise ValueError("Different 10M labels or panel")
    design = dict(screen=SCREEN, source=source, seed=REPEAT, hardware=previous["hardware"],
                  scripts={m.__name__: digest(Path(m.__file__)) for m in (depth, geo, loop, heads, shapes)},
                  code=digest(Path(__file__)), numpy=np.__version__, mlx=mx.__version__)
    return design, manifest, shards, control, screen


def schedule(arm, shards, batch=geo.base.BATCH):
    if (arm not in ARMS or len(shards) != (20 if arm == "long" else 4) or batch < 1
            or len({s["rows"] for s in shards}) != 1 or shards[0]["rows"] <= 0):
        raise ValueError("Unexpected training horizon")
    accelerated = arm != "long"
    n = 6 if arm == "six" else 12
    return dict(inference="attention", size="book", arm=arm, variant=f"144x{n}",
                shape=asdict(SHAPES[n]), passes=2, params=PARAMETERS[n],
                positions=sum(s["rows"] for s in shards), steps=sum((s["rows"]+batch-1)//batch for s in shards),
                seed=REPEAT if accelerated else geo.SEED, blend=.8, shards=shards, batch=batch,
                warmup=geo.base.WARMUP, precision="bf16", optimizer="batched_muon" if accelerated else "muon",
                bias="metal" if accelerated else "ordinary")


def build(spec, *, resume=None, cpu=False):
    if spec != schedule(spec["arm"], spec["shards"], spec["batch"]):
        raise ValueError("Different head count or training protocol")
    fast = spec["optimizer"] == "batched_muon"
    factory = heads.MetalBook if fast and not cpu else shapes.PlainBook
    make = partial(factory, SHAPES[spec["shape"]["heads"]])
    with shapes.batched_muon() if fast else nullcontext():
        net = shapes.Trainer("echo", spec["seed"], spec["steps"], "muon", "bf16", spec["warmup"],
                             resume=resume, model_factory=make)
    if net.size != spec["params"] or net.model.passes != spec["passes"]:
        raise ValueError("Wrong student")
    return net


def load(path):
    row = read(path.with_suffix(".json"))
    spec = schedule(row["arm"], row["shards"], row["batch"])
    geo.verify(spec, row)
    if any(p["passes"] != 2 for p in row["curve"]):
        raise ValueError("Different depth")
    model = shapes.PlainBook(SHAPES[spec["shape"]["heads"]])
    if path.suffix != ".safetensors" or count_params(model) != spec["params"]:
        raise ValueError("Invalid student")
    model.load_weights(str(check(path, row["weights_sha256"])), strict=True)
    model.eval()
    return model


def train(manifest, root, spec, stop, *, cpu=False):
    stop()
    root.mkdir(parents=True, exist_ok=True)
    save(root / "request.json", spec)
    state, curve = None, []
    if (root / "progress.json").exists():
        saved = read(root / "progress.json")
        curve = saved["curve"]
        if (saved["spec"] != spec or saved["state"] != f"state-{(len(curve)-1)%2}.safetensors"
                or any(p["passes"] != 2 for p in curve)):
            raise ValueError("Inconsistent attention restart")
        rev2_prefix._cursor(spec, curve, stop)
        state = check(root / saved["state"], saved["sha256"])
    net = build(spec, resume=state, cpu=cpu)
    if state:
        rev2_prefix.restore(net, curve[-1])
    live = geo.base.Progress(root, spec["positions"], spec["seed"])
    loop.train_blocks(manifest, root, spec, 2, len(spec["shards"]), net, curve, live, stop)
    stop()
    weights = root / "model.safetensors"
    if not (root / "model.json").exists():
        net.save(weights, weights_only=True)
        save(root / "model.json", dict(**spec, curve=curve, weights_sha256=digest(weights),
                                       train_s=sum(r["train_s"] for r in curve)))
    saved = read(root / "model.json")
    if (saved["curve"] != curve or any(saved.get(k) != v for k, v in spec.items())
            or rev2.fingerprint(load(weights).parameters()) != rev2.fingerprint(net.params["weights"])):
        raise ValueError("Different weights or position order")
    live.phase("finished")


def run(work, arms):
    root = work / "v64/attention"
    stop = partial(geo.base.guard, work, root)
    stop()
    design, manifest, shards, _, _ = protocol(work)
    if mx.device_info().get("device_name") != design["hardware"] or mx.default_device() != mx.gpu:
        raise ValueError("Expected the same local GPU")
    root.mkdir(parents=True, exist_ok=True)
    save(root / "study.json", design)
    for arm in arms:
        spec = schedule(arm, shards if arm == "long" else shards[:4])
        print(arm, spec["params"], "parameters,", spec["positions"], "positions", flush=True)
        train(manifest, root / arm, spec, stop)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    if args.execute:
        with trainer_lock(work):
            mx.set_default_device(mx.gpu)
            mx.set_cache_limit(550*2**20)
            run(work, args.arms)
    else:
        print("Add --execute to train locally", args.arms)
