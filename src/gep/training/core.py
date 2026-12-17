"""I/O and optimization for a fixed set of square tokens and legal moves."""
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from ..data.prepare import validate_inputs
from ..models.backbone import ReplyModel


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, result):
    dest = Path(path)
    temp = dest.with_suffix(".json.tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(dest)


def load_base(path):
    model = ReplyModel()
    model.load_weights(str(path), strict=True)
    model.eval()
    return model


def _read_inputs(data, *, minimum=1, seen=None):
    x, a, moves, count = [data[key] for key in ("x", "aux", "m", "count")]
    legal = validate_inputs(x, a, moves, count, minimum=minimum, seen=seen)
    return [mx.array(t, dtype=mx.int32) for t in (x, a, moves)] + [mx.array(legal)]


def inputs(path):
    with np.load(path, allow_pickle=False) as data:
        return _read_inputs(data)


def labeled(path, *, seen=None):
    with np.load(path, allow_pickle=False) as src:
        data = _read_inputs(src, minimum=2, seen=seen)
        scores = src["score"]
    legal = np.asarray(data[3])
    if scores.shape != legal.shape or scores.dtype != np.float32:
        raise ValueError("Expected one float32 score slot per candidate")
    # Validate before softmax so even a tiny illegal weight cannot disappear.
    scored = scores != -1
    if (not np.isfinite(scores).all() or ((scores < 0) & scored).any()
            or (scores > 1).any() or (scored & ~legal).any()
            or not scored.any(1).all()):
        raise ValueError("Invalid probability or missing legal move label")
    v = scores.max(axis=1)
    policy = np.where(scored, np.exp((scores - v[:, None]) / .02), 0.)
    policy /= policy.sum(1, keepdims=True)
    return data + [mx.array(policy), mx.array(v)]


def schedule(steps, rate, warmup):
    return optim.join_schedules([
        optim.linear_schedule(rate / 25, rate, min(warmup, max(1, steps // 2))),
        optim.linear_schedule(rate, rate / 10, max(1, steps // 4)),
    ], [steps * 3 // 4])


def loss_fn(model, x, a, moves, legal, p, target):
    policy, value, _ = model(x, a, moves, legal)
    return (nn.losses.cross_entropy(policy, p, reduction="mean")
            + .5 * nn.losses.binary_cross_entropy(value, target, reduction="mean"))
