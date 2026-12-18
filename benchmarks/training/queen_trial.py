"""Run the locked four-way queen distance study on released CPU players."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np

from benchmarks.data.queen_trial import guard
from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.family_eval import load_checkpoint
from benchmarks.training.finish_replay import (ARCHIVE, BATCH, RATE, RELEASES, endings, objective,
                                               order, read, replay)
from benchmarks.training.rev2_adapt import predict, update
from gep.board import uci_to_idx
from gep.training.core import digest, save_json

ARMS = ("ordinary", "wdl", "subset", "distance")
SEEDS = (6321, 6322)


def masks(data, rows, seed):
    rng = np.random.default_rng(seed)
    wdl = np.zeros_like(data["good"])
    subset = np.zeros_like(wdl)
    for i, row in enumerate(rows):
        flip = row["fen"].split()[1] == "b"
        ids = {uci_to_idx(u, flip) for u in row["winning"]}
        moves = data["m"][i].astype(np.int32)
        wdl[i] = data["legal"][i] & np.isin(64*moves[:, 0] + moves[:, 1], list(ids))
        n = int(data["good"][i].sum())
        if len(ids) != int(wdl[i].sum()) or not 0 < n < len(ids) or (data["good"][i] & ~wdl[i]).any():
            raise ValueError("Invalid exact or WDL mask")
        subset[i, rng.choice(np.flatnonzero(wdl[i]), n, replace=False)] = True
    return dict(wdl=wdl, subset=subset, distance=data["good"])


def fit(work, data, out, size):
    mx.set_default_device(mx.cpu)
    stop = lambda: guard(work)
    stop()
    name, sha = RELEASES[size]
    parent = check(work.parent / f"releases/v1.0.0/{size}.safetensors", sha)
    base, meta = load_checkpoint(parent, expected=name)
    manifest = read(data / "manifest.json")
    rows = read(check(data / "train.json", manifest["files"]["train.json"]))
    n = len(rows)
    if n != 512:
        raise ValueError("Expected the locked 512 ending positions")
    synth = endings([dict(row, target=row["optimal"]) for row in rows])
    archive = replay(work / "v61/data/shard00.npz", 8*n)
    common = {k: np.concatenate((archive[k][:7*n], v)) for k, v in synth.items()}
    prior = predict(base, archive, batch=BATCH, check=stop)
    other = np.concatenate((prior[:7*n], predict(base, synth, batch=BATCH, check=stop)))
    out.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        seq = order(n, seed)
        chosen = masks(synth, rows, seed)
        for arm in ARMS:
            stop()
            dest = out / f"{size}-{arm}-{seed}"
            spec = dict(parent=meta, inference=name, params=meta["params"], arm=arm, seed=seed,
                        archive=ARCHIVE, train_sha256=manifest["files"]["train.json"],
                        script_sha256=digest(__file__), device="cpu", mlx=mx.__version__,
                        positions=len(seq), batch=BATCH, rate=RATE, kl_weight=1.)
            if dest.exists():
                old = read(dest / "model.json")
                if any(old.get(k) != v for k, v in spec.items()):
                    raise ValueError(f"Mismatched previously completed fit {dest}")
                check(dest / "model.safetensors", old["weights_sha256"])
                continue
            task = archive if arm == "ordinary" else common
            good = archive["good"] if arm == "ordinary" else np.concatenate((archive["good"][:7*n], chosen[arm]))
            extra = [good, task["policy"], task["finish"], prior if arm == "ordinary" else other]
            net, _ = load_checkpoint(parent, expected=name)
            info = update(net, task, extra, objective, seq, batch=BATCH, rate=RATE, check=stop)
            with TemporaryDirectory(dir=out) as tmp:
                stage = Path(tmp) / "fit"
                stage.mkdir()
                path = stage / "model.safetensors"
                net.save_weights(str(path))
                save_json(stage / "model.json", dict(**spec, **info, weights_sha256=digest(path)))
                load_checkpoint(path, expected=name)
                stage.rename(dest)
            print(dest, info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "data", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--size", choices=tuple(RELEASES), required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if a.execute:
        fit(a.work, a.data, a.out, a.size)
    else:
        print(f"{a.size}: eight CPU fits of 4,096 visits; add --execute to run.")
