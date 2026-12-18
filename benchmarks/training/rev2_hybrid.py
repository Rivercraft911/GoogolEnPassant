"""Measure one complete BT4 shard, both student widths and the regret objective."""

from time import monotonic

import mlx.core as mx
import numpy as np

from benchmarks.data import rev2_labels as labels
from benchmarks.data.rev2_bt4 import EXPORTS, Teacher
from benchmarks.evaluation.rev2_matches import read
from benchmarks.training.rev2_accel import parity, time_updates, timed_fit


PROBES = {"blunder": ("blunder", 500_000, "none"),
          "book": ("book", 500_000, "none"),
          "regret": ("blunder", 125_000, "regret")}


def teacher_probe(inputs, out, check):
    """Check probabilities from the file the students will actually read."""
    start = monotonic()
    teacher = Teacher(inputs / "bt4.onnx", device="cuda")
    if EXPORTS[teacher.sha] != "f16":
        raise ValueError("Expected FP16 BT4 on CUDA")
    entry = read(inputs / "manifest.json")["shards"][0]
    source = inputs / entry["file"]
    check()
    row = labels.label(teacher, source, entry, out / "bt4-00.npz", batch=256, check=check)
    path = out / "bt4.json"
    info = labels.publish(path, teacher.sha, [row], [entry])
    del teacher
    _, keys = labels.bind(path, [entry], info["labels_sha256"])
    with np.load(source, allow_pickle=False) as src:
        legal = np.arange(src["m"].shape[1]) < src["count"][:, None]
    with np.load(inputs / "bt4-reference.npz", allow_pickle=False) as ref:
        ids = ref["ids"]
        if (ref["source"].item() != entry["sha256"] or EXPORTS[ref["export"].item()] != "f32"
                or len(np.unique(ids)) != 128 or (ids < 0).any()
                or not np.array_equal(legal[ids], ref["legal"])):
            raise ValueError("Wrong archive rows or legal slots for teacher check")
        match = labels.parity(labels.unpack(keys[0], legal)[ids], ref["probs"], ref["legal"])
    return dict(**info, parity=match, rows=row["rows"], label_s=row["seconds"],
                total_s=monotonic() - start, batch=256), keys[0]


def pilot(inputs, out, check):
    check()
    reference = {size: parity(inputs, size) for size in ("blunder", "book")}
    mx.clear_cache()
    teacher, key = teacher_probe(inputs, out, check)
    check()
    updates = time_updates(inputs, out, check, label_key=key)
    fits = {}
    for name, (size, count, aux) in PROBES.items():
        check()
        mx.clear_cache()
        mx.reset_peak_memory()
        job = dict(variant="echo", size=size, seed=6390, positions=count, blend=.8,
                   auxiliary=aux, mode=updates["mode"], labels_sha256=teacher["labels_sha256"])
        info = timed_fit(inputs, out / name, job, check, label_manifest=out / "bt4.json")
        if info["steps"] != (count + 511) // 512 or info["positions"] != count:
            raise ValueError(f"Incomplete {name} calibration")
        fits[name] = info
    return dict(parity=reference, teacher=teacher, fits=fits, **updates)
