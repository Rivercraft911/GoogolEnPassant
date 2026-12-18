"""Bind external teacher probabilities to the exact, immutable V61 training rows."""

from pathlib import Path
from time import monotonic

import numpy as np

from benchmarks.data.rev2_bt4 import ENCODING, EXPORTS, NETWORK
from benchmarks.evaluation.rev2_matches import digest, read, save


def verify(path, sha):
    path = Path(path)
    if path.is_symlink() or digest(path) != sha:
        raise ValueError(f"Changed teacher file {path.name}")
    return path


def identity(export):
    if export not in EXPORTS:
        raise ValueError("Unrecognized BT4 export")
    return dict(version=1, teacher="BT4-it332", network=NETWORK, export=export,
                encoding=ENCODING, temperature=1., head="vanilla")


def bind(manifest, shards, expected=None):
    """Verify the teacher, source rows and their order before any optimizer step."""
    if manifest is None:
        if expected is not None:
            raise ValueError("Missing teacher manifest")
        return {}, []
    path = Path(manifest)
    stamp = digest(path)
    if expected is not None and stamp != expected:
        raise ValueError("Unexpected teacher manifest")
    doc = read(path)
    teacher = identity(doc["export"])
    if any(doc.get(k) != v for k, v in teacher.items()):
        raise ValueError("Changed teacher identity")
    labels = doc["shards"][:len(shards)]
    if len(labels) != len(shards) or len({s["sha256"] for s in labels}) != len(labels):
        raise ValueError("Missing or duplicate teacher output")
    files = []
    for i, (item, source) in enumerate(zip(labels, shards, strict=True)):
        if (item["file"] != f"bt4-{i:02d}.npz" or item["source_sha256"] != source["sha256"]
                or item["rows"] < source["rows"] or item["export"] != teacher["export"]):
            raise ValueError("Wrong teacher shard, row count or order")
        target = verify(path.parent / item["file"], item["sha256"])
        files.append((target, item["sha256"], source["sha256"], teacher["export"]))
    return dict(labels_sha256=stamp, teacher_export=teacher["export"]), files


def unpack(key, legal):
    path, stamp, source, export = key
    with np.load(verify(path, stamp), allow_pickle=False) as data:
        if (data["source"].item() != source or data["export"].item() != export
                or data["encoding"].item() != ENCODING or data["rows"].item() != len(legal)):
            raise ValueError("Teacher labels are for a different source")
        flat = data["probabilities"]
    if flat.dtype != np.float32 or flat.shape != (int(legal.sum()),):
        raise ValueError("Wrong number of legal teacher probabilities")
    dense = np.zeros(legal.shape, np.float32)
    dense[legal] = flat
    validate(dense, legal)
    return dense


def validate(probs, legal):
    if (probs.shape != legal.shape or probs.dtype != np.float32 or not np.isfinite(probs).all()
            or (probs < 0).any() or probs[~legal].any()
            or not np.allclose(probs.sum(1), 1., atol=2e-6, rtol=0)):
        raise ValueError("Invalid teacher policy")


def parity(probs, ref, legal):
    """Compare full legal distributions, including positions with nearly tied favorites."""
    for p in (probs, ref):
        validate(p, legal)
    if len(legal) != 128:
        raise ValueError("Expected 128 teacher references")
    tv = np.abs(probs - ref).sum(1) / 2
    changed = int((probs.argmax(1) != ref.argmax(1)).sum())
    report = dict(changed=changed, mean_tv=float(tv.mean()), max_tv=float(tv.max()))
    if changed > 2 or tv.mean() > .01 or tv.max() > .06:
        raise ValueError(f"Teacher precision check failed: {report}")
    return report


def generate(teacher, data, *, batch, check):
    from gep.data.prepare import validate_inputs
    if batch < 1:
        raise ValueError("Invalid teacher batch")
    x, aux, moves, count = (data[k] for k in ("x", "aux", "m", "count"))
    legal = validate_inputs(x, aux, moves, count, minimum=2)
    result = np.empty(legal.shape, np.float32)
    for start in range(0, len(x), batch):
        check()
        s = slice(start, start + batch)
        result[s] = teacher(x[s], aux[s], moves[s], legal[s])
    validate(result, legal)
    return result, legal


def label(teacher, source, entry, dest, *, batch, check):
    """Store one probability per legal slot. Never overwrite an archive or L1 targets."""
    start = monotonic()
    identity(teacher.sha)
    if dest.exists():
        raise FileExistsError(dest)
    with np.load(verify(source, entry["sha256"]), allow_pickle=False) as data:
        probs, legal = generate(teacher, data, batch=batch, check=check)
    if len(legal) != entry["rows"]:
        raise ValueError("Different shard length")
    check()
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, probabilities=probs[legal], source=entry["sha256"], export=teacher.sha,
             encoding=ENCODING, rows=len(legal))
    stamp = digest(tmp)
    reconstructed = unpack((tmp, stamp, entry["sha256"], teacher.sha), legal)
    np.testing.assert_array_equal(probs, reconstructed)
    tmp.replace(dest)
    return dict(file=dest.name, sha256=stamp, rows=len(legal), source_sha256=entry["sha256"],
                export=teacher.sha, seconds=monotonic() - start)


def publish(path, export, files, shards):
    if len(files) != len(shards) or not files:
        raise ValueError("Incomplete teacher cache")
    spec = dict(**identity(export), shards=files)
    if path.exists() and read(path) != spec:
        raise ValueError("Different teacher cache")
    tmp = path.with_suffix(".pending.json")
    save(tmp, spec)
    metadata, _ = bind(tmp, shards)
    tmp.replace(path)
    return metadata
