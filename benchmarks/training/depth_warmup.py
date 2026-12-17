"""Compare one versus two passes early in EchoWorkspace training on one shard.

Both arms resume at full depth before evaluation. Only the standard training
objective is used. This benchmark never promotes a player or opens blind data.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np

from gep.models.echo_workspace import EchoWorkspace
from gep.evaluation.evaluate import predict
from gep.evaluation.puzzles import read_puzzles
from gep.training.scale_core import Trainer, run_steps
from gep.evaluation.scale_eval import _measure, _paired
from gep.training.core import digest, labeled, save_json
from benchmarks.evaluation.puzzle_cache import load_puzzle_cache


NAMES = ("standard", "staged")
BATCH = 1024
BLOCK = 8


def schedule(switch, steps, rows):
    """Use whole timing blocks and at least one warm block in each phase."""
    if (switch % BLOCK or steps % BLOCK or switch < 2 * BLOCK
            or steps - switch < 2 * BLOCK or steps * BATCH > rows):
        raise ValueError("Use two phases of at least 16 steps in multiples of 8 within one shard")
    for start in range(0, steps, BLOCK):
        yield start, NAMES if start // BLOCK % 2 == 0 else NAMES[::-1]


def trainer(seed, *, short=False, resume=None):
    if short and resume is not None:
        raise ValueError("Restarts always use both passes")
    model = Trainer("echo-workspace", seed, 9780, "muon", "bf16", 500, resume=resume)
    # Set the Python loop bound before the compiled update is traced.
    if short:
        model.model.passes = 1
    return model


def same_state(a, b):
    left = dict(tree_flatten([a.params, a.opt.state]))
    right = dict(tree_flatten([b.params, b.opt.state]))
    if left.keys() != right.keys():
        return False
    return all(x.dtype == right[k].dtype and x.shape == right[k].shape
               and np.array_equal(np.asarray(x), np.asarray(right[k])) for k, x in left.items())


def restart(net, step, seed, path):
    """Do not change the loop bound inside an already traced function."""
    net.save(path)
    full = trainer(seed, resume=path)
    if (net.step_number != step or full.step_number != step
            or full.model.passes != 2 or not same_state(net, full)):
        raise RuntimeError("Model or optimizer changed during the depth transition")
    return full


def timing(records, switch):
    # Omit the first block in each phase for both arms. Cold tracing is often asymmetric.
    groups = {
        "early": [r for r in records if 0 < r["start"] < switch],
        "full": [r for r in records if r["start"] > switch],
        "including_trace": records,
    }
    result = {}
    for key, rows in groups.items():
        rates = {k: len(rows) * BLOCK * BATCH / sum(r[k]["seconds"] for r in rows) for k in NAMES}
        result[key] = dict(rates=rates, speedup=rates["staged"] / rates["standard"])
    costs = {k: switch / result["early"]["rates"][k] +
             (len(records) * BLOCK - switch) / result["full"]["rates"][k] for k in NAMES}
    result["projected_warm_speedup"] = costs["standard"] / costs["staged"]
    return result


def score(nets, dev, puzzles, out, pins):
    boards = labeled(dev)
    with np.load(dev, allow_pickle=False) as z:
        scores = z["score"]
    panel = load_puzzle_cache(puzzles, out / "cache", out / "pins", expected_sha256=pins["puzzles"])
    lines = read_puzzles(puzzles)
    hard = np.array([int(g["Rating"]) >= 1600 for g in lines])
    if not np.array_equal(panel.names, [g["PuzzleId"] for g in lines]):
        raise ValueError("Misaligned puzzle cache")
    metrics, choices, flags = {}, {}, {}
    for name, net in nets.items():
        net.save(out / f"{name}.safetensors")
        model = EchoWorkspace()
        model.update(net.params["weights"])
        model.eval()
        logits, = predict(model, boards[:4])
        metric, choices[name] = _measure(logits, boards[4], scores, np.asarray(boards[3]))
        result = panel.score(model, return_solved=True)
        f = flags[name] = np.asarray(result["solved_flags"], dtype=bool)
        metrics[name] = dict(dev=metric, lines=int(f.sum()), hard=int(f[hard].sum()))
    paired = {"dev": _paired(choices["standard"], choices["staged"])}
    for name, subset in (("all", np.ones(len(hard), dtype=bool)), ("hard", hard)):
        delta = flags["staged"][subset].astype(int) - flags["standard"][subset]
        se = float(delta.std(ddof=1) * np.sqrt(len(delta))) if len(delta) > 1 else None
        paired[name] = dict(n=len(delta), net=int(delta.sum()), se=se)
    return dict(scores=metrics, paired=paired)


def verified(path):
    expected = json.loads(path.with_suffix(".json").read_text())["sha256"]
    if digest(path) != expected:
        raise ValueError(f"Digest mismatch for {path.name}")
    return expected


def run(args):
    train, dev = args.data / "part00.npz", args.data / "dev.npz"
    pins = dict(train=verified(train), dev=verified(dev), puzzles=digest(args.puzzles))
    data = labeled(train)
    order = np.random.default_rng([args.seed, 0]).permutation(len(data[0])).astype(np.int32)
    pins["shuffle"] = hashlib.sha256(order.tobytes()).hexdigest()
    blocks = list(schedule(args.switch, args.steps, len(order)))
    order = mx.array(order)
    mx.eval(data, order)
    args.out.mkdir(parents=True, exist_ok=False)
    nets = {k: trainer(args.seed, short=(k == "staged")) for k in NAMES}
    if not same_state(*nets.values()):
        raise RuntimeError("Players started from different states")
    report = dict(pins=pins, seed=args.seed, switch=args.switch, steps=args.steps,
                  visits_per_arm=args.steps * BATCH, timing=[], mlx=mx.__version__)
    for start, names in blocks:
        if (args.out / "STOP").exists():
            raise SystemExit("Stopped before the next paired block")
        if start == args.switch:
            for k, net in nets.items():
                nets[k] = restart(net, start, args.seed, args.out / f"{k}-switch.safetensors")
        row = dict(start=start)
        for k in names:
            net = nets[k]
            mx.synchronize()
            begin = time.perf_counter()
            losses = run_steps(net, data, order[start * BATCH:(start + BLOCK) * BATCH], BATCH)
            mx.synchronize()
            elapsed = time.perf_counter() - begin
            if net.step_number != start + BLOCK:
                raise RuntimeError("Update counter mismatch")
            row[k] = dict(seconds=elapsed, policy=float(losses[:, 0].mean()),
                          value=float(losses[:, 1].mean()))
        report["timing"].append(row)
        save_json(args.out / "progress.json", report)
        print(start + BLOCK, row, flush=True)
    report["speed"] = timing(report["timing"], args.switch)
    report.update(score(nets, dev, args.puzzles, args.out, pins))
    save_json(args.out / "result.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "puzzles", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--seed", type=int, default=701)
    parser.add_argument("--switch", type=int, default=64)
    parser.add_argument("--steps", type=int, default=96)
    mx.set_cache_limit(384 * 2**20)
    result = run(parser.parse_args())
    print(result["speed"], result["scores"], result["paired"])
