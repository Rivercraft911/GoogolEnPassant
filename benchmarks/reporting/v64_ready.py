"""Read-only inventory of what a fresh 180M Book run could reuse after the 60M study."""

import argparse
import json
import math
from pathlib import Path

from benchmarks.data.rev2_cache import BLOCK, check
from benchmarks.data.rev2_scale_pool import TARGET
from benchmarks.data.rev2_scale_read import Selection
from benchmarks.evaluation.rev2_matches import L1, digest, read
from benchmarks.training.rev2_scale_pair import BATCH, verify_inputs

RESULTS = Path(__file__).resolve().parents[1] / "results"


def source_parts(batches, skip):
    """Index source files once, including files split at the cache boundary."""
    if type(skip) is not int or not 0 <= skip < len(batches):
        raise ValueError("Expected a nonempty suffix")
    return sorted({part for blocks in batches[skip:] for part, lo, hi in blocks})


def verify_source(folder, entry):
    path = folder / entry["file"]
    if (path.parent != folder or path.is_symlink() or entry["rows"] != BLOCK
            or path.stat().st_size != entry["bytes"]):
        raise ValueError("Unexpected training source")
    check(path, entry["sha256"])
    return entry["bytes"]


def estimate(target, rows, costs, rate):
    """Project from the measured prefix. A new optimizer starts at zero."""
    n = len(rows) * BLOCK
    if (not rows or not n < target or target % BLOCK or costs["labeled"] != n
            or not math.isfinite(rate) or rate <= 0 or any(
                r["rows"] != BLOCK or r["bytes"] <= 0
                or not 0 < r["seconds"] <= r["preparation_s"] < math.inf for r in rows)):
        raise ValueError("Inconsistent cache, timing or budget")
    teacher = sum(r["seconds"] for r in rows)
    prep = sum(r["preparation_s"] for r in rows)
    if teacher != costs["teacher_s"] or prep != costs["preparation_including_teacher_s"]:
        raise ValueError("Different preparation times")
    size = sum(r["bytes"] for r in rows)
    ratio = (target - n) / n
    return dict(target=target, cached=n, remaining=target-n, existing_bytes=size,
                additional_bytes=round(size*ratio), teacher_s=teacher*ratio,
                preparation_including_teacher_s=prep*ratio, rate=rate, from_scratch_s=target/rate,
                updates=target//BLOCK * math.ceil(BLOCK/BATCH))


def audit(work):
    cache = work / "v63/scale-cache"
    pool = work / "v63/scale-holdout"

    def guard():
        if any((work / sub / "STOP").exists() for sub in
               ("v64", "v64/scale", "v63/control", "v63/scale-cache", "v27/control")):
            raise SystemExit("Stop requested")

    guard()
    study = RESULTS / "v64-laws.json"
    results = read(study)
    fit = results["fits"]["60"]
    index = digest(RESULTS / "v63-scale-holdout.json")
    selected = Selection(work, pool, index)
    check(work / "v23/kilroy/weights.safetensors", L1)
    # Only check the existing receipt digest. Never play or score reserved cases.
    held = read(RESULTS / "v64-holdout.json")
    check(work / "v64/holdout/verified.json", held["verified"])
    folder = work / "v64/scale/book-6411-60m"
    completion = read(check(folder / "completed.json", fit["completion"]))
    request = read(check(folder / "request.json", completion["request"]))
    model = read(check(folder / "model.json", fit["metadata"]))
    check(folder / "model.safetensors", fit["weights"])
    if (request["positions"] != 60_000_000 or request["selection"] != index
            or request["manifest"] != fit["manifest"] or request["audit"] != fit["verification"]
            or completion["model"] != fit["metadata"] or request["seed"] != 6411):
        raise ValueError("Different 60M control")
    blocks = request["positions"] // BLOCK
    raw = verify_inputs(cache, fit["manifest"], index, fit["verification"], "metal",
                        guard, blocks=blocks)
    rows = raw["shards"]
    last = model["curve"][-20:]
    if (len(model["curve"]) != blocks or last[0]["positions"] != 50_500_000
            or last[-1]["positions"] != 60_000_000):
        raise ValueError("Missing timing for the last 10M")
    rate = 10_000_000 / sum(r["train_s"] for r in last)
    projection = estimate(TARGET, rows, results["costs"], rate)
    parts = source_parts(selected.plan["batches"], blocks)
    total = 0
    for part in parts:
        guard()
        total += verify_source(selected.folder, selected.sources[f"part{part:02d}"])
    guard()
    return dict(basis="60M prefix, ordinary Book", selection=index, results=digest(study),
                manifest=fit["manifest"], verification=fit["verification"], holdout=held["verified"],
                target_blocks=len(selected.plan["batches"]), cached_blocks=blocks,
                remaining_sources=len(parts), remaining_source_bytes=total, estimate=projection)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    print(json.dumps(audit(parser.parse_args().work.resolve()), indent=2, allow_nan=False))
