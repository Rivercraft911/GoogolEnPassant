"""Build an explicit, local-only input list for the Rev 2 development sprint."""
import argparse
import gzip
import hashlib
from pathlib import Path
import shutil

import numpy as np

from benchmarks.data.rev2_cache import PROTECTED, check
from benchmarks.data.rev2_sprint import MANIFEST, SPLITS
from benchmarks.evaluation.rev2_matches import L1, digest, read, save


BOOKS = "d216027e4a5cc620e33ce4a7726dd255bae3b0ca14099db7c63f84f80a1d414e"
REFERENCE = "50ebfd182461305cde3c2694761b4a1a8d136187a1ae487ae7ce3f0c133033d5"
DEVELOPMENT = "481b0e7c2e97c57c1c4b498583ea340b82567f8bce7d5638503a9fd299166539"
DEV_FIELDS = ("x", "aux", "m", "count", "score")


def pack(path, folder, expected):
    """Round-trip each raw shard before accepting the transport copy."""
    dest = folder / (path.name + ".gz")
    if not dest.exists():
        tmp = dest.with_suffix(".tmp")
        with check(path, expected).open("rb") as source, tmp.open("wb") as sink:
            with gzip.GzipFile(filename="", fileobj=sink, mode="wb", compresslevel=1, mtime=0) as gz:
                shutil.copyfileobj(source, gz, 2**20)
        tmp.replace(dest)
    with gzip.open(dest, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Corrupt transport copy of {path.name}")
    return dest


def reference(weights, dev, out, *, size="blunder"):
    """Save CPU predictions on a trained network. No optimizer or training run."""
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    from benchmarks.models.rev2 import build
    from gep.training.core import labeled
    from gep.training.scale_core import compute_weights
    model = build(size, "echo")
    model.load_weights(str(weights), strict=True)
    model.eval()
    batch = [x[:128] for x in labeled(dev)[:4]]
    results = dict(legal=np.asarray(batch[3]))
    for dtype in ("fp32", "bf16"):
        model.update(compute_weights(model.parameters(), dtype))
        logits, value, _ = model(*batch)
        results[dtype] = np.asarray(logits)
        results[dtype + "_value"] = np.asarray(value)
    np.savez(out, **results)


def prepare(work, count, *, label_manifest=None):
    """Pack only the selected prefix for calibration, the 5M screen or 10M transfer."""
    if count not in (2, 10, 20):
        raise ValueError("Choose two, ten or twenty shards")
    data = work / "v61/data"
    root = work / "v62"
    folder = root / "transfer"
    folder.mkdir(parents=True, exist_ok=True)
    original = read(check(data / "manifest20.json", MANIFEST))
    dev = check(work / "v59/panel/dev.npz", original["dev"])
    with np.load(dev, allow_pickle=False) as inputs:
        np.savez(folder / "dev.npz", **{k: inputs[k] for k in DEV_FIELDS})
    ref = check(work / "v61/runs/select/blunder-echo-6131/model.safetensors", REFERENCE)
    reference(ref, folder / "dev.npz", folder / "reference.npz")
    files = {"dev.npz": folder / "dev.npz", "reference.npz": folder / "reference.npz",
             "reference.safetensors": ref}
    files["l1.safetensors"] = check(work / "v23/kilroy/weights.safetensors", L1)
    if count == 2:
        lines = read(check(work / "v61/openings/dev.json", DEVELOPMENT))
        files["probe.json"] = folder / "probe.json"
        save(files["probe.json"], lines[:32])
    else:
        books = read(check(root / "openings/manifest.json", BOOKS))["books"]
        for stage in SPLITS:
            name = stage + ".json"
            files[name] = check(root / "openings" / name, books[stage]["sha256"])
    shards = []
    for i, source in enumerate(original["shards"][:count]):
        audit = read(data / f"audit{i:02d}.json")
        if (source["file"] != f"shard{i:02d}.npz" or source["teacher"] != L1
                or source["rows"] != 500000 or audit != dict(source=source["sha256"],
                    protected=list(PROTECTED.values()), checker=1)):
            raise ValueError(f"Missing or inconsistent audit for shard {i}")
        item = {k: source[k] for k in ("file", "rows", "sha256")}
        path = pack(data / source["file"], folder, item["sha256"])
        files[path.name] = path
        shards.append(item)
        print("Verified", path.name, path.stat().st_size, flush=True)
    if len({s["sha256"] for s in shards}) != count:
        raise ValueError("Missing or duplicate shards")
    meta = folder / f"manifest-{count}.json"
    save(meta, dict(shards=shards, dev=digest(files["dev.npz"]), source=MANIFEST))
    files["manifest.json"] = meta
    suffix = ""
    if label_manifest is not None:
        from benchmarks.data.rev2_labels import bind
        details, keys = bind(label_manifest, shards)
        suffix = "-" + details["labels_sha256"]
        files["bt4.json"] = Path(label_manifest)
        files.update({key[0].name: key[0] for key in keys})
    checks = inventory(files)
    save(folder / f"inventory-{count}{suffix}.json", checks)
    return files, checks


def inventory(files):
    return {name: dict(sha256=digest(path), bytes=path.stat().st_size) for name, path in files.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--count", type=int, choices=(2, 10, 20), required=True)
    parser.add_argument("--label-manifest", type=Path)
    args = parser.parse_args()
    _, checks = prepare(args.work, args.count, label_manifest=args.label_manifest)
    print(len(checks), "files,", sum(v["bytes"] for v in checks.values()), "bytes")
