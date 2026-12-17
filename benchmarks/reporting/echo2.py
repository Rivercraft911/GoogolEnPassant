"""Replay each Echo 2 trial and repeat evaluation with only the comparison disabled."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.training.echo2 import BASE_ARMS, PLAYERS
from benchmarks.training.scale_screen import evaluate
from gep.models.backbone import count_params
from gep.training.core import digest, labeled, save_json


def paired(left, right, draws=10000):
    """Resample boards after averaging matched seed differences on each board."""
    if len(left) != len(right) or not left or draws < 1:
        raise ValueError("Expected matching seeds and positive bootstrap count")
    differences = []
    for a, b in zip(left, right, strict=True):
        loss = a["loss"] - b["loss"]
        hits = a["hit"].astype(float) - b["hit"].astype(float)
        differences.append(np.column_stack([loss, 100 * hits]))
    by_board = np.mean(differences, axis=0)
    rng = np.random.default_rng(5252)
    n = len(by_board)
    bootstrap = np.empty((draws, 2))
    for start in range(0, draws, 32):
        sample = bootstrap[start:start + 32]
        ids = rng.integers(n, size=(len(sample), n))
        sample[:] = by_board[ids].mean(axis=1)
    low, high = np.quantile(bootstrap, [.025, .975], axis=0)
    loss, hits = by_board.mean(axis=0)
    return dict(loss=float(loss), loss_ci95=[float(low[0]), float(high[0])],
                hits_pp=float(hits), hits_ci95_pp=[float(low[1]), float(high[1])],
                seeds_with_lower_loss=sum(bool(d[:, 0].mean() < 0) for d in differences))


def replay(root, name, seed, dev, scores):
    path = root / f"{name}-{seed}"
    record = json.loads(path.with_suffix(".json").read_text())
    weights, predictions = path.with_suffix(".safetensors"), path.with_suffix(".npz")
    model = PLAYERS[name]()
    if (record["model"] != name or record["seed"] != seed
            or record["weights"] != digest(weights)
            or record["predictions"] != digest(predictions)
            or record["params"] != count_params(model)):
        raise ValueError(f"Model or file mismatch for {path.name}")
    model.load_weights(str(weights), strict=True)
    stats, raw = evaluate(model, dev, scores, record["batch"])
    with np.load(predictions, allow_pickle=False) as saved:
        for key in ("pred", "hit", "loss"):
            np.testing.assert_allclose(raw[key], saved[key], rtol=0, atol=1e-6)
        if saved["metrics"].shape != (record["steps"], 2) or not np.isfinite(saved["metrics"]).all():
            raise ValueError("Invalid training losses")
    if (stats["hits"] != record["hits"] or stats["unscored"] != record["unscored"]
            or abs(stats["ce"] - record["ce"]) > 1e-6):
        raise ValueError("Evaluation mismatch")
    off = None
    if name != "echo":
        model.pair = mx.zeros_like(model.pair)
        base, off = evaluate(model, dev, scores, record["batch"])
        record["comparison_off"] = dict(**base, changed=int((raw["pred"] != off["pred"]).sum()))
    return record, raw, off


def report(root, dev_path, seeds, *, centered=False):
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Each seed must appear once")
    dev = labeled(dev_path)
    dev_hash = digest(dev_path)
    with np.load(dev_path, allow_pickle=False) as data:
        scores = data["score"]
    results = {}
    arms = tuple(PLAYERS) if centered else BASE_ARMS
    rows = {k: [] for k in arms}
    rows.update({k + "_off": [] for k in arms if k != "echo"})
    conditions = set()
    for seed in seeds:
        initial = set()
        for name in arms:
            r, raw, off = replay(root, name, seed, dev, scores)
            order = np.random.default_rng(seed).permutation(r["positions"]).astype(np.int32)
            if (r["data"]["dev"] != dev_hash or r["dev_positions"] != len(scores)
                    or sha256(order.tobytes()).hexdigest() != r["order"]):
                raise ValueError("Development split or training order mismatch")
            conditions.add((r["data"]["train"], r["positions"], r["batch"],
                            r["steps"], r["precision"], r["optimizer"]))
            initial.add(r["init"])
            results[f"{name}-{seed}"] = r
            rows[name].append(raw)
            if off is not None:
                rows[name + "_off"].append(off)
        if len(initial) != 1 or len(conditions) != 1:
            raise ValueError("Trials do not share training conditions")
    contrasts = [("policy", "echo"), ("uniform", "echo"), ("policy", "uniform"),
                 ("policy", "policy_off"), ("uniform", "uniform_off")]
    if centered:
        contrasts.extend([("centered", "echo"), ("centered", "policy"),
                          ("centered", "centered_off")])
    comparisons = {f"{a}_minus_{b}": paired(rows[a], rows[b]) for a, b in contrasts}
    return dict(seeds=seeds, runs=results, differences=comparisons,
                bootstrap=dict(unit="board", draws=10000, seed=5252))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[5201, 5202, 5203])
    parser.add_argument("--centered", action="store_true", help="Include the V53 follow-up")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    save_json(args.out, report(args.runs, args.dev, args.seeds, centered=args.centered))


if __name__ == "__main__":
    main()
