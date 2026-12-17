"""Interleave independent players on identical shuffled data with recoverable checkpoints."""
import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import time

import mlx.core as mx
import numpy as np

from .scale_core import ARCH, Trainer, run_steps
from ..data.prepared import load_prepared
from .core import digest, labeled, save_json

NAMES = ("compact", "pawn", "workspace", "reply", "pawn-full")
CHECKS = (500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000)


def events(out, **fields):
    event = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), **fields)
    line = json.dumps(event, allow_nan=False)
    with (out / "events.jsonl").open("a") as f:
        f.write(line + "\n")
    print(line, flush=True)
    save_json(out / "latest.json", event)


def archive(data, name, rows, wait):
    path = data / f"{name}.npz"
    marker = path.with_suffix(".json")
    deadline = time.monotonic() + wait
    while not marker.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Missing {marker}")
        time.sleep(5)
    desc = json.loads(marker.read_text())
    if desc["rows"] != rows or digest(path) != desc["sha256"]:
        raise ValueError(f"Size or digest mismatch for {path}")
    return path, desc["sha256"]


def pin(path, desc):
    if path.exists():
        if json.loads(path.read_text()) != desc:
            raise ValueError(f"Different experiment or data at {path}. Use a fresh output folder")
    else:
        save_json(path, desc)


def segments(rows, batch, first):
    # Give every model an early smoke checkpoint without adding an optimizer step.
    prefix = 64 * batch
    if first and rows > prefix:
        return [(0, prefix), (prefix, rows)]
    return [(0, rows)]


def commit(trainer, dest, seen, prev, timing):
    slot = dest / f"resume-{seen}.safetensors"
    weights = dest / f"model-{seen}.safetensors"
    trainer.save(slot)
    trainer.save(weights, weights_only=True)
    record = dict(seen=seen, step=trainer.step_number, params=trainer.size,
                  resume=slot.name, state_sha256=digest(slot), weights=weights.name,
                  weights_sha256=digest(weights), **timing)
    save_json(dest / f"model-{seen}.json", record)
    save_json(dest / "progress.json", record)
    # Only remove superseded optimizer snapshots. All inference checkpoints remain.
    if prev:
        old = dest / f"resume-{prev['seen']}.safetensors"
        if old.name == prev["resume"] and old != slot:
            old.unlink(missing_ok=True)
    return record


def restore(dest, conf, name):
    path = dest / "progress.json"
    prev = json.loads(path.read_text()) if path.is_file() else None
    resume = None
    if prev:
        resume = dest / prev["resume"]
        if digest(resume) != prev["state_sha256"] or digest(dest / prev["weights"]) != prev["weights_sha256"]:
            raise ValueError(f"Corrupted checkpoint in {dest}")
    t = Trainer(name, conf["seed"], conf["steps"], conf["optimizer"], conf["precision"],
                conf["warmup"], resume)
    if t.size >= 1_000_000 or t.step_number != (prev["step"] if prev else 0):
        raise RuntimeError(f"Parameter budget or step counter failure in {name}")
    return t, prev


def score(out, data, names, seen, final, puzzles, reference, wait):
    from ..evaluation.scale_eval import evaluate

    split = "blind" if final else "dev"
    target = out / f"{split}-{seen}.json"
    if target.exists():
        return
    boards, _ = archive(data, split, 32768, wait)
    weights = {name: out / name / f"model-{seen}.safetensors" for name in names}
    for path in weights.values():
        if digest(path) != json.loads(path.with_suffix(".json").read_text())["weights_sha256"]:
            raise ValueError(f"Model changed before evaluation: {path}")
    extras = dict(reference=reference) if final and reference else {}
    events(out, event="evaluating", split=split, seen=seen)
    ablate = final and bool({"workspace", "compact"}.intersection(names))
    report = evaluate(weights, boards, puzzles if final else None, ablate=ablate, **extras)
    save_json(target, report)
    events(out, event="scored", split=split, seen=seen, file=target.name)


def train(args):
    out, data = args.out, args.data
    names = tuple(args.arms)
    if len(set(names)) != len(names) or min(args.rows, args.shards, args.batch, args.warmup) <= 0:
        raise ValueError("Expected distinct arms and positive settings")
    steps = math.ceil(args.rows / args.batch) * args.shards
    n = args.shards * args.rows
    conf = dict(format=1, arms=list(names), seed=args.seed, rows=args.rows, shards=args.shards,
                batch=args.batch, optimizer=args.optimizer, precision=args.precision,
                warmup=args.warmup, steps=steps, target=n, mlx=mx.__version__,
                puzzles=digest(args.puzzles) if args.puzzles else None,
                eval_enabled=not args.no_eval, reference=bool(args.reference))
    if args.reference:
        pin(out / "reference.json", {"sha256": digest(args.reference)})
    pin(out / "config.json", conf)
    events(out, event="start", **conf)
    trainers, progress = {}, {}
    for name in names:
        (out / name).mkdir(exist_ok=True)
        trainers[name], progress[name] = restore(out / name, conf, name)
    events(out, event="ready", params={k: t.size for k, t in trainers.items()})
    through = getattr(args, "through_shard", None) or args.shards
    if any(rec and rec["seen"] > through * args.rows for rec in progress.values()):
        raise ValueError("Requested stopping point precedes an existing checkpoint")
    for index in range(through):
        key = f"part{index:02d}"
        path, sha = archive(data, key, args.rows, args.wait)
        order = np.random.default_rng([args.seed, index]).permutation(args.rows).astype(np.int32)
        pin(out / f"{key}.json", dict(sha256=sha, order=hashlib.sha256(order.tobytes()).hexdigest()))
        inputs = None
        for start, stop in segments(args.rows, args.batch, index == 0):
            before = index * args.rows + start
            after = index * args.rows + stop
            for name in names:
                prev = progress[name]
                total = prev["seen"] if prev else 0
                if total >= after:
                    continue
                if total != before:
                    raise ValueError(f"Invalid resume point for {name}: {total} vs {before}")
                if inputs is None:
                    cache = getattr(args, "prepared_cache", None)
                    # archive() above always checks the source, including on cache hits.
                    inputs = (load_prepared(path, sha, *cache, verified=True)
                              if cache else labeled(path))
                    if len(inputs[0]) != args.rows:
                        raise ValueError(f"Wrong row count for {path}")
                    mx.eval(inputs)
                trainer = trainers[name]
                events(out, event="training", arm=name, seen=before, shard=index)
                t0 = time.monotonic()

                def log(step, count, losses):
                    if step % 32 == 0 or count == stop - start:
                        events(out, event="update", arm=name, seen=before + count,
                               positions_s=round(count / (time.monotonic() - t0)),
                               policy=float(losses[:, 0].mean()), value=float(losses[:, 1].mean()))

                stats = run_steps(trainer, inputs, mx.array(order[start:stop]), args.batch, log)
                elapsed = time.monotonic() - t0
                expected = index * math.ceil(args.rows / args.batch) + math.ceil(stop / args.batch)
                if trainer.step_number != expected:
                    raise RuntimeError("Wrong number of updates")
                timing = dict(seconds=elapsed, positions_s=round((stop - start) / elapsed),
                              policy=float(stats[-8:, 0].mean()), value=float(stats[-8:, 1].mean()))
                progress[name] = commit(trainer, out / name, after, prev, timing)
                events(out, event="checkpoint", arm=name, seen=after, step=expected, **timing)
                mx.clear_cache()
            if not args.no_eval and (after in CHECKS or after == n):
                score(out, data, names, after, after == n, args.puzzles, args.reference, args.wait)
        del inputs
    if through < args.shards:
        events(out, event="paused", seen=through * args.rows, arms=list(names))
        return
    events(out, event="complete", seen=n, arms=list(names))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--prepared-cache", nargs=2, type=Path, metavar=("TENSORS", "PINS"),
                   help="Reuse validated training tensors across runs. Keep trusted digest "
                        "pins outside the tensor directory. The source files are still required.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=list(ARCH), default=NAMES)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--seed", type=int, default=701)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--rows", type=int, default=500_000)
    p.add_argument("--shards", type=int, default=20)
    p.add_argument("--through-shard", type=int,
                   help="Pause after this many shards, preserving the full schedule and optimizer state")
    p.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--puzzles", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--no-eval", action="store_true")
    p.add_argument("--wait", type=int, default=3600, help="Seconds to wait for a pending shard")
    args = p.parse_args()
    if args.through_shard is not None and not 1 <= args.through_shard <= args.shards:
        p.error("--through-shard must be between 1 and --shards")
    if args.reference and not args.puzzles:
        p.error("--reference requires --puzzles")
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            train(args)
        except BaseException as exc:
            events(args.out, event="stopped", reason=repr(exc))
            raise


if __name__ == "__main__":
    main()
