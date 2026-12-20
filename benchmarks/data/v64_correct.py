"""Find persistent archive disagreements on CPU and tag every prior Book exposure."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from benchmarks.data.rev2_cache import BLOCK, check
from benchmarks.evaluation.rev2_matches import L1, digest, read, save


SEED = 640121
BASE = "75abdec19f1ec85dee66a0ef1893bf2e5aceead329e6069252e211874794506d"
BASE_INFO = "7f5f89a2d60403d7492b8568caa6b209e2da05fca01924cca2a651617da3c0e3"
INITIAL = "417266d8dc073289d2601d5ee5059cc1cd0004b4223a08a2027ae1d4cff9dd72"
ORIGINAL = "62af6d3b7b7408ace2796f549e997d39eacebeaa05740021594ac49bd54306cd"
GROUPS = ("persistent", "recovered", "small", "uniform")
FIELDS = ("x", "aux", "m", "legal", "target", "value")


def cpu():
    import mlx.core as mx
    mx.set_default_device(mx.cpu)


def guard(work):
    for folder in ("v63/control", "v63/scale-cache", "v64", "v64/corrections"):
        if (work/folder/"STOP").exists():
            raise SystemExit(f"Stop requested in {folder}")


def root(work, broad=False):
    folder = work/"v64/corrections"
    return folder/"broad" if broad else folder


def parent(work):
    path = work/"v61/runs/confirm/book-candidate-6221/model.safetensors"
    check(path.with_suffix(".json"), BASE_INFO)
    return check(path, BASE)


def families(x, aux):
    cpu()
    from benchmarks.data.rev2_exposure import records
    return records(x, aux, 0)[:, :32].copy().view("V32").ravel()


def index(work):
    """Sorted, lossless, 32-byte canonical placement keys, including all four orientations."""
    out = root(work)
    path = out/"original.npy"
    receipt = out/"original.json"
    if not receipt.exists():
        base = work/"v61/data"
        shards = read(check(base/"manifest20.json", ORIGINAL))["shards"]
        if len(shards) != 20:
            raise ValueError("Expected all twenty original shards")
        keys = np.empty(len(shards)*BLOCK, "V32")
        for i, row in enumerate(shards):
            guard(work)
            with np.load(check(base/row["file"], row["sha256"])) as f:
                keys[i*BLOCK:(i+1)*BLOCK] = families(f["x"], f["aux"])
        guard(work)
        keys.sort()
        count = 1 + int((keys[1:] != keys[:-1]).sum())
        if count != 9_990_448:
            raise ValueError("Placement count differs from V63 exposure audit")
        with tempfile.NamedTemporaryFile(dir=out) as handle:
            np.save(handle, keys)
            handle.flush()
            path.unlink(missing_ok=True)
            path.hardlink_to(handle.name)
        save(receipt, dict(source=ORIGINAL, families=count, sha256=digest(path)))
    report = read(receipt)
    if report["source"] != ORIGINAL or report["families"] != 9_990_448:
        raise ValueError("Wrong exposure index")
    return np.load(check(path, report["sha256"]), mmap_mode="r")


def exposed(keys, sample):
    return keys[np.minimum(np.searchsorted(keys, sample), len(keys)-1)] == sample


def flags(scores, teacher, target):
    favorite = teacher.argmax(1)
    label = target.argmax(1)
    rows = np.arange(len(favorite))
    current = scores[rows, favorite]
    gap = scores.max(1) - current
    known = (current >= 0) & (gap > .10)
    better = scores[rows, label] > current
    persistent = known & ~better
    if np.any(persistent & (label != favorite)):
        raise ValueError("Ambiguous tied target")
    return dict(persistent=persistent, recovered=known & better,
                small=(current >= 0) & (gap > 0) & (gap <= .10) & (label == favorite))


def sample_rows(groups, shard):
    rng = np.random.default_rng([SEED, shard])
    masks = dict(persistent=groups["persistent"])
    n = len(masks["persistent"])
    if shard == 0:
        for name in ("recovered", "small"):
            selected = rng.choice(np.flatnonzero(groups[name]), 512, replace=False)
            masks[name] = np.zeros(n, bool)
            masks[name][selected] = True
        masks["uniform"] = np.zeros(n, bool)
        masks["uniform"][rng.choice(n, 1024, replace=False)] = True
    else:
        masks["uniform"] = np.zeros(n, bool)
        # Disjoint replay pool, sampled independently of the parent and engine.
        selected = rng.choice(np.flatnonzero(~masks["persistent"]), 4096, replace=False)
        masks["uniform"][selected] = True
    selected = np.flatnonzero(np.logical_or.reduce(list(masks.values())))
    return selected, {k: v[selected] for k, v in masks.items()}


def source(work, shard):
    folder = work/"v63/scale-cache"
    first = read(check(folder/"manifest1.json", INITIAL))
    row = read(folder/f"shard{shard:03d}.json")
    if (row["index"] != shard or row["request"] != first["request"] or row["teacher"] != L1
            or row["rows"] != BLOCK or row["file"] != f"shard{shard:03d}.npz"
            or (not shard and row != first["shards"][0])):
        raise ValueError("Unexpected scale input")
    return check(folder/row["file"], row["sha256"]), row["sha256"]


def extract(work, shard, keys):
    from benchmarks.training.rev2 import load_inputs

    guard(work)
    path, stamp = source(work, shard)
    inputs = [np.asarray(part) for part in load_inputs(path, BLOCK, .8)]
    with np.load(path) as source_data:
        scores, teacher = source_data["score"], source_data["teacher"]
        x, aux, moves = [source_data[k] for k in ("x", "aux", "m")]
    groups = flags(scores, teacher, inputs[4])
    counts = {k: int(mask.sum()) for k, mask in groups.items()}
    if shard == 0 and (counts["persistent"], counts["recovered"]) != (2202, 2548):
        raise ValueError("First-block counts changed")
    ids, masks = sample_rows(groups, shard)
    arrays = {k: data[ids] for k, data in zip(FIELDS, inputs, strict=True)}
    arrays.update(x=x[ids], aux=aux[ids], m=moves[ids], teacher=teacher[ids], score=scores[ids],
                  source_row=ids, shard=np.full(len(ids), shard, dtype=np.int32), **masks)
    arrays["family"] = families(arrays["x"], arrays["aux"])
    arrays["seen"] = exposed(keys, arrays["family"])
    arrays["late"] = (arrays["x"] != 0).sum(1) <= 12
    return arrays, dict(source=stamp, counts=counts)


def load(path):
    stamp = read(path.with_suffix(".json"))["sha256"]
    with np.load(check(path, stamp)) as rows:
        return dict(rows)


def store(path, data, spec):
    """Publish only complete files. Keep all position records off the repository."""
    with tempfile.NamedTemporaryFile(dir=path.parent) as handle:
        np.savez_compressed(handle, **data)
        handle.flush()
        if path.with_suffix(".json").exists():
            raise FileExistsError(path)
        path.unlink(missing_ok=True)
        path.hardlink_to(handle.name)
    save(path.with_suffix(".json"), dict(**spec, sha256=digest(path)))


def collect(work, shards):
    cpu()
    from benchmarks.training.rev2 import load_model
    from benchmarks.training.rev2_adapt import predict

    guard(work)
    out = root(work)/"samples"
    out.mkdir(parents=True, exist_ok=True)
    keys = index(work)
    model = load_model(parent(work))
    for shard in shards:
        guard(work)
        path = out/f"{shard:03d}.npz"
        spec = dict(seed=SEED, parent=BASE, index=ORIGINAL, shard=shard)
        if path.with_suffix(".json").exists():
            prior = read(path.with_suffix(".json"))
            if any(prior[k] != v for k, v in spec.items()) or prior["source"] != source(work, shard)[1]:
                raise ValueError("Incompatible sample")
            check(path, prior["sha256"])
            continue
        data, meta = extract(work, shard, keys)
        # Reserve random replay rows outside shard 0 without running Book over them.
        ids = np.flatnonzero(data["persistent"] | (shard == 0))
        subset = {k: data[k][ids].astype(np.int32) for k in ("x", "aux", "m")}
        subset["legal"] = data["legal"][ids]
        logits = predict(model, subset, check=lambda: guard(work))
        book = np.full(len(data["x"]), -1, dtype=np.int32)
        book[ids] = logits.argmax(1)
        data["book"] = book
        shared = data["persistent"] & (book == data["teacher"].argmax(1))
        stats = dict(unique_rows=len(book), shared=int(shared.sum()),
                     shared_unseen=int((shared & ~data["seen"]).sum()),
                     persistent_seen=int((data["persistent"] & data["seen"]).sum()))
        store(path, data, dict(**spec, **meta, stats=stats))
        print("Block", shard, meta["counts"], stats, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--shards", type=int, nargs="+", required=True)
    args = p.parse_args()
    if not all(0 <= i < 20 for i in args.shards):
        p.error("Use the first 20 scale blocks")
    collect(args.work, args.shards)


if __name__ == "__main__":
    main()
