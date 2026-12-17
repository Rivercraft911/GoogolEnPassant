"""Rebuild the ordered Rev 2 inputs from the screened V27 archives or audit a cache.

    python -m benchmarks.data.rev2_cache --work ../work --out NEW_DIR --shards 20
    python -m benchmarks.data.rev2_cache --work ../work --verify MANIFEST --device cpu

The audit compares every board, move and archive label and rescores sampled rows.
Use the original manifest for exact checkpoint provenance. Wall times vary on rebuild.
"""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from benchmarks.data.rev2_openings import PINS, views
from benchmarks.evaluation.rev2_matches import L1, digest, l1_long, read, save


FIELDS = ("x", "aux", "m", "count", "score")
BLOCK = 500_000
PROTECTED = {
    "v59/panel/dev.npz": "72adc11a5db06c19100a9913fcd4a6794324c87a058147345c25822c6f3c1199",
    "v61/protected.npz": "cdd1afc3fc048370be1809047d8603047df9dd6b34d6b456522a2f91f2666f7b",
    "v61/openings/protected.npz": "b35f91aecd8c396fa97f2038a1590bbe4a9174aa9e4aaf542c6de817c8f5bbb6",
}


def check(path, stamp):
    if digest(path) != stamp:
        raise ValueError(f"Input digest mismatch for {path}")
    return path


def blocked(work):
    keys = set()
    for name, sha in PROTECTED.items():
        with np.load(check(work / name, sha)) as rows:
            for x in rows["x"]:
                keys.update(views(x.tobytes()))
    return keys


def segment(work, info, start, end):
    """Apply the original material mask before taking the selected range."""
    path = check(work / "v7/ready/180m" / info["file"], info["sha256"])
    mask = check(work / "v27/data" / info["mask"], info["mask_sha256"])
    ids = np.flatnonzero(np.unpackbits(np.load(mask, allow_pickle=False)))
    if not 0 <= start < end <= len(ids) == info["accepted"] or ids[-1] >= info["rows"]:
        raise ValueError("Inconsistent V27 mask or segment")
    with np.load(path) as data:
        return {k: data[k][ids[start:end]] for k in FIELDS}


def source(work, i):
    if i < 2:
        key = "v27/data/screen.json"
        info = read(check(work / key, PINS[key]))["train"][i]
        with np.load(check(work / "v27/data" / info["file"], info["sha256"])) as data:
            return {k: data[k] for k in FIELDS}
    key = "v27/data/long.json"
    plan = read(check(work / key, PINS[key]))
    parts = [segment(work, plan["sources"][name], start, end)
             for name, start, end in plan["shards"][i - 2]["segments"]]
    return {k: np.concatenate([d[k] for d in parts]) for k in FIELDS}


def audit(path, expected, stamp, generate, *, samples=256):
    from gep.data.prepare import validate_inputs

    with np.load(check(path, stamp)) as cache:
        for k in FIELDS:
            np.testing.assert_array_equal(cache[k], expected[k], strict=True)
        teacher = cache["teacher"]
    legal = validate_inputs(*(expected[k] for k in FIELDS[:-1]), minimum=2)
    if (teacher.dtype != np.float32 or teacher.shape != legal.shape or not np.isfinite(teacher).all()
            or (teacher < 0).any() or teacher[~legal].any()
            or not np.allclose(teacher.sum(1), 1., atol=2e-6, rtol=0)):
        raise ValueError("Invalid teacher target")
    ids = np.linspace(0, len(teacher) - 1, min(samples, len(teacher)), dtype=int)
    new = generate({k: expected[k][ids] for k in FIELDS[:-1]})
    diff = float(np.max(np.abs(new - teacher[ids])))
    flips = int((new.argmax(axis=1) != teacher[ids].argmax(axis=1)).sum())
    if not np.isfinite(diff) or diff > 1e-5 or flips:
        raise ValueError(f"Teacher disagreement on {flips} choices, maximum difference {diff}")
    return dict(file=path.name, rows=len(teacher), checked=len(ids), max_error=diff, flips=flips)


def run(work, *, out, verify, shards, device, stop):
    import mlx.core as mx
    mx.set_default_device(mx.cpu if device == "cpu" else mx.gpu)
    mx.set_cache_limit(550 * 2**20)
    from benchmarks.data.teacher_cache import compiled_teacher, legal_targets

    def guard():
        if any(p.exists() for p in stop):
            raise SystemExit("Stop requested")

    guard()
    dev = PROTECTED["v59/panel/dev.npz"]
    cache = read(verify) if verify else None
    if verify:
        shards = len(cache["shards"])
        if cache["dev"] != dev:
            raise ValueError("Different development set")
    if not 1 <= shards <= 122:
        raise ValueError("Expected between one and 122 shards")
    reserved = blocked(work)
    teacher = check(work / "v23/kilroy/weights.safetensors", L1)
    predict = compiled_teacher(l1_long(teacher, square_logits=True))
    if out:
        out.mkdir(parents=True, exist_ok=False)

    def generate(data):
        return legal_targets(predict, data, check=guard)

    rows = []
    for i in range(shards):
        guard()
        data = source(work, i)
        if len(data["x"]) != BLOCK or any(x.tobytes() in reserved for x in data["x"]):
            raise ValueError(f"Incorrect count or protected position in shard {i}")
        if verify:
            item = cache["shards"][i]
            if item["teacher"] != L1 or item["rows"] != BLOCK:
                raise ValueError("Wrong teacher or shard size")
            info = audit(verify.parent / item["file"], data, item["sha256"], generate)
        else:
            path = out / f"shard{i:02}.npz"
            started = monotonic()
            soft = generate(data)
            elapsed = monotonic() - started
            np.savez(path, **data, teacher=soft)
            info = dict(file=path.name, rows=BLOCK, sha256=digest(path), teacher=L1, seconds=elapsed)
        rows.append(info)
        print(info, flush=True)
    record = dict(shards=rows, dev=dev)
    if out:
        save(out / f"manifest{shards}.json", record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--verify", type=Path)
    p.add_argument("--shards", type=int, default=20)
    p.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    p.add_argument("--stop", type=Path, action="append", default=[])
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
