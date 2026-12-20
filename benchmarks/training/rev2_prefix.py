"""Reuse an audited, pre-decay optimizer state in a longer Echo schedule."""

import hashlib
import json
import math
import shutil

import mlx.core as mx
import numpy as np

from gep.training.core import digest
from gep.training.scale_core import make_optimizer


def _fixed(spec):
    return {k: v for k, v in spec.items()
            if k not in ("positions", "steps", "shards", "share_from", "prefix_blocks")}


def _split(spec):
    """A legal split ends a full block and includes no step during cooldown."""
    steps = [math.ceil(row["rows"] / spec["batch"]) for row in spec["shards"]]
    if (spec["variant"] != "echo" or spec["optimizer"] != "muon"
            or spec["steps"] != sum(steps)
            or spec["positions"] != sum(s["rows"] for s in spec["shards"])
            or set(spec) & {"teacher_adjustment", "labels_sha256", "auxiliary", "snapshots"}):
        raise ValueError("Only complete, fixed-label Echo schedules can share a prefix")
    cut = 3 * spec["steps"] // 4
    if cut < 2 * spec["warmup"]:
        raise ValueError("Short schedule would change warmup")
    for i, end in enumerate(np.cumsum(steps), 1):
        if end == cut:
            return i
    raise ValueError("Decay boundary is inside a block")


def check_rates(short, long, warmup):
    """Compare both learning rates for every shared step, including step zero."""
    cut = 3 * short // 4
    if short >= long or cut < 2 * warmup:
        raise ValueError("Invalid schedule extension")
    with mx.stream(mx.cpu):
        indices = mx.arange(cut + 2, dtype=mx.uint64)
        def rates(n):
            return [np.asarray(o._schedulers["learning_rate"](indices))
                    for o in make_optimizer("muon", n, warmup).optimizers]
        for a, b in zip(rates(short), rates(long), strict=True):
            if not np.array_equal(a[:cut], b[:cut]) or a[-1] >= b[-1]:
                raise ValueError("Different learning rates on shared steps or no new cooldown")


def _order_hash(spec, i):
    order = np.random.default_rng([spec.get("order_seed", spec["seed"]), i]).permutation(
        spec["shards"][i]["rows"]).astype(np.int32)
    return hashlib.sha256(order.tobytes()).hexdigest()


def _cursor(spec, curve, check):
    positions = step = 0
    if not 0 < len(curve) <= len(spec["shards"]):
        raise ValueError("Invalid checkpoint length")
    for i, row in enumerate(curve):
        check()
        n = spec["shards"][i]["rows"]
        positions += n
        step += math.ceil(n / spec["batch"])
        if (row["positions"] != positions or row["step"] != step
                or row["order"] != _order_hash(spec, i)):
            raise ValueError("Wrong cursor or permutation in training history")


def _verify_state(out, spec, curve):
    split = spec["prefix_blocks"]
    if len(curve) >= split:
        item = curve[split - 1]
        path = out / "prefix.safetensors"
        if (item["step"] != 3 * spec["steps"] // 4 or path.is_symlink()
                or digest(path) != item.get("prefix_state_sha256")):
            raise ValueError("Invalid pre-decay optimizer state")


def prepare(spec, parent, check):
    """Bind the next stage to a completed run, without touching its files."""
    spec.update(prefix_blocks=_split(spec), numpy=np.__version__)
    if parent is None:
        return []
    doc = json.loads((parent / "progress.json").read_text())
    source = doc["spec"]
    record = json.loads((parent / "model.json").read_text())
    split = _split(source)
    if (source["prefix_blocks"] != split or _fixed(spec) != _fixed(source)
            or source["shards"] != spec["shards"][:len(source["shards"])]
            or any(record.get(k) != v for k, v in source.items())
            or record["curve"] != doc["curve"] or len(record["curve"]) != len(source["shards"])
            or digest(parent / "model.safetensors") != record["weights_sha256"]):
        raise ValueError("Source fit is incomplete or has a different recipe, seed or block order")
    check_rates(source["steps"], spec["steps"], spec["warmup"])
    _cursor(source, record["curve"], check)
    _verify_state(parent, source, record["curve"])
    first = record["curve"][:split]
    spec["share_from"] = dict(model_sha256=digest(parent / "model.json"),
                              state_sha256=first[-1]["prefix_state_sha256"],
                              steps=first[-1]["step"], positions=first[-1]["positions"])
    return first


def validate(out, spec, curve, inherited):
    if curve[:len(inherited)] != inherited:
        raise ValueError("Shared history changed")
    _cursor(spec, curve, lambda: None)
    _verify_state(out, spec, curve)


def _state_hash(trainer):
    from benchmarks.training.rev2 import fingerprint
    return fingerprint(dict(weights=trainer.params["weights"], optimizer=trainer.opt.state))


def capture(out, spec, row, path, trainer):
    """Publish the state before its progress record. Never reuse a rotating filename."""
    row["random_key"] = mx.random.state[0].tolist()
    row["tensors_sha256"] = _state_hash(trainer)
    if row["step"] == 3 * spec["steps"] // 4:
        temporary = out / "prefix.tmp"
        shutil.copyfile(path, temporary)
        row["prefix_state_sha256"] = digest(path)
        if digest(temporary) != row["prefix_state_sha256"]:
            raise ValueError("Failed to retain optimizer checkpoint")
        temporary.replace(out / "prefix.safetensors")


def restore(trainer, row):
    if trainer.step_number != row["step"] or _state_hash(trainer) != row["tensors_sha256"]:
        raise ValueError("Reloaded weights or optimizer differ")
    hi, lo = row["random_key"]
    mx.random.seed((hi << 32) | lo)
    if mx.random.state[0].tolist() != row["random_key"]:
        raise ValueError("Random stream changed on restart")
