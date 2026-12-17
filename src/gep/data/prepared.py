"""Optional cache for repeated training loads of a verified, immutable shard.

Keep the small digest pins in a trusted directory independent of the cache.
A pin is established only by running training.labeled on the original shard.
This cache contains derived tensors, so retain the original data for auditing.
Only use with the standard per-shard validation (no external exclusion set).
"""
import hashlib
import io
from pathlib import Path
import platform
import re
from tempfile import NamedTemporaryFile

import mlx.core as mx
import numpy as np

from .. import board
from ..training import core as training
from . import prepare as data

FORMAT_VERSION = 1


def _key(source_sha256):
    # Include the validation and target code, including the policy temperature.
    versions = [source_sha256, str(FORMAT_VERSION), platform.machine(),
                np.__version__, mx.__version__]
    versions.extend(training.digest(p) for p in
                    (__file__, training.__file__, data.__file__, board.__file__))
    return hashlib.sha256("\n".join(versions).encode()).hexdigest()


def _pack(stream, tensors):
    mx.eval(tensors)
    x, aux, moves, legal, policy, value = map(np.asarray, tensors)
    # Preserve float32 probabilities exactly, including sparse rows and ties.
    # Use the observed width so unusual archives never silently lose labels.
    slots = int(np.count_nonzero(policy, axis=1).max())
    indices = np.full((len(x), slots), data.WIDTH, dtype=np.uint8)
    probabilities = np.zeros((len(x), slots), dtype=np.float32)
    for start in range(0, len(x), 8192):
        block = slice(start, start + 8192)
        active = policy[block] != 0
        used = np.arange(slots) < active.sum(axis=1)[:, None]
        indices[block][used] = np.nonzero(active)[1]
        probabilities[block][used] = policy[block][active]
    np.savez(stream, x=x.astype(np.uint8), aux=aux.astype(np.uint8),
             moves=moves.astype(np.uint8), count=legal.sum(1, dtype=np.uint8),
             indices=indices, probabilities=probabilities, value=value)


def _unpack(path, expected):
    # Check and decode the same bytes, even if a concurrent writer replaces path.
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Prepared cache digest mismatch")
    with np.load(io.BytesIO(payload), allow_pickle=False) as src:
        features = [mx.array(src[k], dtype=mx.int32) for k in ("x", "aux", "moves")]
        count, idx, prob, value = (src[k] for k in ("count", "indices", "probabilities", "value"))
    legal = np.arange(data.WIDTH, dtype=np.uint8) < count[:, None]
    policy = np.zeros((len(count), data.WIDTH), dtype=np.float32)
    for i in range(idx.shape[1]):
        rows = np.flatnonzero(idx[:, i] < data.WIDTH)
        policy[rows, idx[rows, i]] = prob[rows, i]
    return features + [mx.array(legal), mx.array(policy), mx.array(value)]


def _publish(path, write):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            stream.seek(0)
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.close()
            tmp.replace(path)
            return sha
        finally:
            tmp.unlink(missing_ok=True)


def load_prepared(source, sha256, cache_dir, pins_dir, *, verified=False):
    """Return the same six tensors as training.labeled for a single train shard.

    Use verified=True only immediately after scale.archive verified this
    immutable source. Default calls always hash the source. A missing pin
    triggers a fresh validation. A mismatching pinned payload fails closed.
    Pin directories must remain private and outside untrusted cache storage.
    """
    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError("Expected a lowercase SHA-256 digest")
    cache, pins = Path(cache_dir).resolve(), Path(pins_dir).resolve()
    if pins.is_relative_to(cache):
        raise ValueError("Keep trusted pins outside the prepared cache directory")
    if not verified and training.digest(source) != sha256:
        raise ValueError("Source archive digest mismatch")
    key = _key(sha256)
    path, pin = cache / f"{key}.npz", pins / f"{key}.sha256"
    if pin.is_file() and path.is_file():
        return _unpack(path, pin.read_text(encoding="ascii").strip())

    tensors = training.labeled(source)
    if training.digest(source) != sha256:
        raise ValueError("Source archive changed during preparation")
    cache.mkdir(parents=True, exist_ok=True)
    pins.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Publish the payload first. An interrupted, unpinned write is never used.
    expected = _publish(path, lambda f: _pack(f, tensors))
    _publish(pin, lambda f: f.write((expected + "\n").encode("ascii")))
    return tensors
