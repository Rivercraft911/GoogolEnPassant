"""Measure dependence on earlier board states in two fitted depth-mixing students."""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.evaluation.rev2_league import roster
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.training.rev2 import load_model
from benchmarks.training.scale_screen import evaluate
from gep.training.core import labeled


def paths(blocks):
    """The first stored state is the input to the first block on pass one."""
    if type(blocks) is not int or blocks < 2:
        raise ValueError("Need at least two block applications")
    return [(src, dst) for dst in range(blocks) for src in range(dst)]


def variants(pair, blocks):
    mask = np.array([src == 0 for src, _ in paths(blocks)])
    if (pair.shape != (2, len(mask)) or not np.isfinite(pair).all()
            or (pair.std(axis=1) == 0).any()):
        raise ValueError("Expected two finite, learned skip vectors")
    return dict(original=pair, remove_all=np.zeros_like(pair), remove_input=pair * ~mask,
                only_input=pair * mask, exchange=pair[::-1].copy())


def coefficients(pair, blocks):
    variants(pair, blocks)
    initial = np.array([src == 0 for src, _ in paths(blocks)])
    return dict(weights=pair.tolist(), sign_agreements=int(np.sum(pair[0] * pair[1] > 0)),
                correlation=float(np.corrcoef(pair)[0, 1]),
                input_fraction_l1=(np.abs(pair[:, initial]).sum(1) / np.abs(pair).sum(1)).tolist())


def run(work, plan):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550 * 2**20)
    arms = read(plan)
    players, stamps, seeds = roster({a: arms[a] for a in ("echo", "depth_mix")}, "echo")
    weights = [players["depth_mix"][s] for s in seeds]
    models = [load_model(p) for p in weights]
    blocks = len(models[0].blocks) * models[0].passes
    records = [read(p.with_suffix(".json")) for p in weights]
    panel = work / "v59/panel/dev.npz"
    if (digest(panel) != read(work / "v61/data/manifest20.json")["dev"]
            or any(r["variant"] != "depth_mix" or r["seed"] != seed for seed, r in zip(seeds, records))):
        raise ValueError("Unexpected development cases or checkpoints")
    rows = labeled(panel)
    with np.load(panel) as src:
        scores = src["score"]
    if len(scores) != 8192:
        raise ValueError("Require the complete development set")
    pair = np.stack([np.asarray(m.experiment_skip) for m in models])
    report = dict(role="exploratory", size=records[0]["size"], seeds=seeds, weights=stamps["depth_mix"],
                  panel=digest(panel), cases=len(scores), paths=[list(x) for x in paths(blocks)],
                  positions=records[0]["positions"], final=coefficients(pair, blocks), learning={}, tests={})
    for mark in records[0].get("snapshots", []):
        earlier = []
        for p, record in zip(weights, records, strict=True):
            path = p.parent / f"at-{mark}" / p.name
            row, = [r for r in record["curve"] if r["positions"] == mark]
            if digest(path.with_suffix(".json")) != row["snapshot_sha256"]:
                raise ValueError("Mismatched snapshot")
            earlier.append(np.asarray(load_model(path).experiment_skip))
        report["learning"][str(mark)] = coefficients(np.stack(earlier), blocks)

    originals = []
    for name, vectors in variants(pair, blocks).items():
        metrics = []
        for i, (model, v) in enumerate(zip(models, vectors, strict=True)):
            if (work / "v63/control/STOP").exists():
                raise InterruptedError("Stop requested")
            model.experiment_skip = mx.array(v)
            result, raw = evaluate(model, rows, scores, 128)
            if name == "original":
                if abs(result["ce"] - records[i]["dev"]["ce"]) > .0001:
                    raise ValueError("Unmatched ordinary-move loss")
                originals.append(raw)
            result.update(changed=int(np.sum(raw["pred"] != originals[i]["pred"])),
                          ce_delta=float((raw["loss"] - originals[i]["loss"]).mean()))
            metrics.append(result)
            print(name, seeds[i], result, flush=True)
        report["tests"][name] = metrics
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "arms", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    args = p.parse_args()
    save(args.out, run(args.work.resolve(), args.arms))
