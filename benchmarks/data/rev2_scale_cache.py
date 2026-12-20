"""Prepare resumable, compressed training blocks for the verified 180M archive on the SSD.

These archives use the same NumPy fields as the 10M fits. No cloud calls or optimizer steps.
"""
import argparse
from contextlib import nullcontext
import fcntl
import hashlib
from pathlib import Path
import tempfile
from time import monotonic
import zipfile

import numpy as np

from benchmarks.data.rev2_bundle import DEV_FIELDS
from benchmarks.data.rev2_cache import BLOCK, FIELDS, PROTECTED, audit, check
from benchmarks.data.rev2_labels import validate
from benchmarks.data.rev2_scale_pool import TARGET
from benchmarks.data.rev2_scale_read import Selection
from benchmarks.evaluation.rev2_matches import L1, digest, l1_long, read, save

TRAIN_DEV = "f082dff870858b564cdd53be7e66ac6f217315214b42ab69d9f27ff9f0ba022f"


def development(work, folder):
    """Keep the same five arrays as the 10M Book worker. Leave FEN and provenance on the Mac."""
    source = check(work/"v59/panel/dev.npz", PROTECTED["v59/panel/dev.npz"])
    dest = folder / "dev.npz"
    if dest.is_symlink():
        raise ValueError("Unexpected development panel link")
    with np.load(source, allow_pickle=False) as raw:
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                new = Path(tmp) / "dev.npz"
                np.savez(new, **{k: raw[k] for k in DEV_FIELDS})
                dest.hardlink_to(check(new, TRAIN_DEV))
        with np.load(check(dest, TRAIN_DEV), allow_pickle=False) as data:
            if tuple(data.files) != tuple(DEV_FIELDS):
                raise ValueError("Unexpected development fields")
            for key in DEV_FIELDS:
                np.testing.assert_array_equal(raw[key], data[key], strict=True)
    return TRAIN_DEV


def write_block(target, rows):
    """Use ordinary, lossless .npz. Require the original bytes on a separate read."""
    required = (*FIELDS, "teacher")
    if set(rows) != set(required):
        raise ValueError("Unexpected training fields")
    if target.is_symlink() or target.exists():
        raise FileExistsError(target)
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for key in required:
            with archive.open(key + ".npy", "w", force_zip64=True) as f:
                np.lib.format.write_array(f, rows[key], allow_pickle=False)
    with np.load(target, allow_pickle=False) as data:
        for key, array in rows.items():
            loaded = data[key]
            if (loaded.dtype != array.dtype or loaded.shape != array.shape
                    or not np.array_equal(loaded.view(np.uint8), array.view(np.uint8))):
                raise ValueError(f"Changed {key} after compression")


def seal(path):
    return dict(bytes=path.stat().st_size, sha256=digest(path))


def verify_file(path, entry):
    if path.is_symlink() or path.stat().st_size != entry["bytes"]:
        raise ValueError("Unexpected compressed training file")
    check(path, entry["sha256"])


def build_block(folder, index, request, source, generate, guard):
    """Commit the receipt before publication so a crash cannot leave an unaudited training file."""
    path = folder / f"shard{index:03d}.npz"
    receipt = path.with_suffix(".json")
    pending = path.with_suffix(".pending")
    spec = dict(file=path.name, request=request, rows=BLOCK, teacher=L1, index=index)
    if receipt.is_symlink() or pending.is_symlink() or path.is_symlink():
        raise ValueError("Unexpected link in output")
    if receipt.exists():
        entry = read(receipt)
        if any(entry.get(k) != v for k, v in spec.items()):
            raise ValueError("Changed selection or block order")
        verify_file(path if path.exists() else pending, entry)
    else:
        if path.exists():
            raise ValueError("Existing block has no receipt")
        start = monotonic()
        rows = source(index)
        if len(rows["x"]) != BLOCK:
            raise ValueError("Expected a full block")
        guard()
        begin = monotonic()
        probs = generate(rows)
        elapsed = monotonic() - begin
        validate(probs, np.arange(rows["score"].shape[1]) < rows["count"][:, None])
        guard()
        pending.unlink(missing_ok=True)
        write_block(pending, dict(**rows, teacher=probs))
        entry = dict(**spec, **seal(pending), seconds=elapsed, preparation_s=monotonic()-start,
                     legal=int(rows["count"].sum()), policy_sha256=hashlib.sha256(probs).hexdigest())
        save(receipt, entry)
    if not path.exists():
        pending.rename(path)
    return entry


def run(work, folder, summary, blocks, device, *, verify=None, pool=None, check_stop=None):
    import mlx.core as mx
    from benchmarks.data.teacher_cache import compiled_teacher, legal_targets
    from benchmarks.training.rev2_confirm import trainer_lock

    def guard():
        if check_stop is not None:
            check_stop()
        if any(p.exists() for p in [folder/"STOP", work/"v63/control/STOP", work/"v27/control/STOP"]):
            raise SystemExit("Stop requested")

    if not 1 <= blocks <= TARGET // BLOCK:
        raise ValueError("Expected 1 to 360 blocks")
    guard()
    selected = Selection(work, pool if pool is not None else work/"v63/scale-pool", summary)
    weights = check(work/"v23/kilroy/weights.safetensors", L1)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"lock").open("a") as lock, (trainer_lock(work) if device == "metal" else nullcontext()):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dev = development(work, folder)
        mx.set_default_device(mx.gpu if device == "metal" else mx.cpu)
        mx.set_cache_limit(550 * 2**20)
        predict = compiled_teacher(l1_long(weights, square_logits=True))

        def generate(rows):
            return legal_targets(predict, rows, batch=64, check=guard)

        manifest = folder / f"manifest{blocks}.json"
        base = dict(selection=summary, dev=dev, teacher=L1, batch=64, format=1)
        if verify is not None:
            doc = read(check(manifest, verify))
            if (doc["request"] != digest(folder/"request.json") or len(doc["shards"]) != blocks
                    or any(doc.get(k) != v for k, v in base.items())):
                raise ValueError("Changed training manifest")
            request = read(folder/"request.json")
            if any(request.get(k) != v for k, v in base.items()):
                raise ValueError("Changed request")
            checks = []
            for i, item in enumerate(doc["shards"]):
                guard()
                if (item["file"] != f"shard{i:03d}.npz" or item["index"] != i
                        or item["request"] != doc["request"] or item["rows"] != BLOCK or item["teacher"] != L1):
                    raise ValueError("Incorrect shard order or length")
                path = folder/item["file"]
                if (path.is_symlink() or path.stat().st_size != item["bytes"]
                        or item != read(path.with_suffix(".json"))):
                    raise ValueError("Training block does not match its receipt")
                result = audit(path, selected.load(i), item["sha256"], generate)
                with np.load(path, allow_pickle=False) as data:
                    if (hashlib.sha256(data["teacher"]).hexdigest() != item["policy_sha256"]
                            or int(data["count"].sum()) != item["legal"]):
                        raise ValueError("Different policy or legal move count")
                checks.append(result)
                print("Audited", i, result["max_error"], flush=True)
            save(folder/f"verified{blocks}-{device}.json", dict(manifest=verify, checks=checks,
                                                               mlx=mx.__version__, device=device))
            return
        save(folder/"request.json", dict(**base, mlx=mx.__version__, device=device))
        request = digest(folder/"request.json")
        shards = []
        for i in range(blocks):
            guard()
            entry = build_block(folder, i, request, selected.load, generate, guard)
            shards.append(entry)
            print("Verified", i, entry["bytes"], round(entry["preparation_s"], 2), flush=True)
        if len({s["sha256"] for s in shards}) != blocks:
            raise ValueError("Repeated training block")
        save(manifest, dict(**base, request=request, shards=shards))
        print(manifest.name, digest(manifest), sum(r["bytes"] for r in shards), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--summary-sha256", required=True)
    parser.add_argument("--pool", type=Path, help="Directory of the pinned row selection")
    parser.add_argument("--blocks", required=True, type=int)
    parser.add_argument("--device", required=True, choices=["cpu", "metal"])
    parser.add_argument("--verify", metavar="MANIFEST_SHA256", help="Check the selected prefix and rescore samples")
    args = parser.parse_args()
    work = args.work.resolve()
    run(work, work/"v63/scale-cache", args.summary_sha256, args.blocks, args.device, verify=args.verify,
        pool=args.pool)


if __name__ == "__main__":
    main()
