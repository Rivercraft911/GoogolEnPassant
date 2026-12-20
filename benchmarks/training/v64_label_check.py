"""Measure a complete block of alternative FP32 labels without publishing training data."""

import argparse
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import monotonic

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import BLOCK, check
from benchmarks.data.teacher_cache import compiled_teacher, legal_targets
from benchmarks.evaluation.rev2_matches import L1, digest, l1_long, read, save
from benchmarks.models import v64_teacher
from benchmarks.training.rev2_confirm import trainer_lock
from benchmarks.training.v64_scale import FIRST, guard
from benchmarks.training.v64_speed import differences


def compare(ref, alt):
    stats = differences(ref, alt)
    rows = np.arange(len(ref))
    original, other = ref.argmax(1), alt.argmax(1)
    regret = ref[rows, original] - ref[rows, other]
    stats.update(changed_rows=int((ref != alt).any(axis=1).sum()),
                 max_lost_probability=float(regret.max()),
                 ref=sha256(ref).hexdigest(), alt=sha256(alt).hexdigest())
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--original32", action="store_true",
                   help="Check the smaller batch with the original FP32 attention")
    args = p.parse_args()
    work, out = args.work.resolve(), args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    batch, attention = (32, None) if args.original32 else (64, v64_teacher.fused)
    stop = partial(guard, work, out.parent)
    stop()
    path = check(work/"v63/scale-cache/shard000.npz", FIRST)
    weights = check(work/"v23/kilroy/weights.safetensors", L1)
    with np.load(path, allow_pickle=False) as data:
        rows = {key: data[key] for key in ("x", "aux", "m", "count")}
        ref = data["teacher"]
    if len(ref) != BLOCK:
        raise ValueError("Incomplete label batch")
    with trainer_lock(work):
        mx.set_default_device(mx.gpu)
        mx.set_cache_limit(550*2**20)
        predict = compiled_teacher(l1_long(weights, square_logits=True, attention=attention))
        start = monotonic()
        alt = legal_targets(predict, rows, batch=batch, check=stop)
        seconds = monotonic() - start
    result = compare(ref, alt)
    receipt = read(path.with_suffix(".json"))
    if result["ref"] != receipt["policy_sha256"] or receipt["sha256"] != FIRST:
        raise ValueError("Unverified control labels")
    result.update(rows=BLOCK, batch=batch, seconds=seconds, rate=BLOCK/seconds,
                  reference_s=receipt["seconds"], teacher=L1, file=FIRST, mlx=mx.__version__,
                  hardware=mx.device_info().get("device_name"),
                  kernel="original" if attention is None else digest(Path(v64_teacher.__file__)))
    out.parent.mkdir(parents=True, exist_ok=True)
    save(out, result)
    print(result)


if __name__ == "__main__":
    main()
