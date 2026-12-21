"""Extend the verified 60M Book labels to the selected 180M positions on the SSD."""

import argparse
import math
from pathlib import Path

import mlx.core as mx

from benchmarks.data.rev2_cache import BLOCK, check
from benchmarks.data.rev2_scale_pool import TARGET
from benchmarks.evaluation.rev2_matches import L1, digest, read, save
from benchmarks.training import rev2_scale_pair, v64_scale as scale


SEED, OLD, COUNT = 6411, 120, TARGET // BLOCK
RESULTS = Path(__file__).resolve().parents[1] / "results"
INVENTORY = "f01b9e366d04dcf86f9184dfb6cda4cb5e8cb2c2af66d31427b0b0304d92ff64"


def guard(work, folder):
    scale.guard(work, folder)
    if (work / "v65/STOP").exists():
        raise SystemExit("Stop requested for V65")


def plan(work):
    """Bind the selection and parent receipts before starting any new labeling."""
    base = read(check(RESULTS/"v64-ready.json", INVENTORY))
    folder = work/"v63/scale-cache"
    check(work/"v63/scale-holdout/summary.json", scale.INDEX)
    check(work/"v23/kilroy/weights.safetensors", L1)
    prior = read(check(folder/f"manifest{OLD}.json", base["manifest"]))
    old = read(check(folder/f"verified{OLD}-metal.json", base["verification"]))
    source = read(check(folder/"request.json", prior["request"]))
    if (base["selection"] != scale.INDEX or base["cached_blocks"] != OLD
            or base["target_blocks"] != COUNT or COUNT != 360 or OLD*BLOCK != 60_000_000
            or len(prior["shards"]) != OLD or len(old["checks"]) != OLD
            or old["manifest"] != base["manifest"] or source["device"] != "metal"
            or source["mlx"] != mx.__version__ or source["teacher"] != L1
            or source["batch"] != 64 or source["selection"] != scale.INDEX):
        raise ValueError("Expected the verified 60M labels and original teacher")
    return prior, dict(selection=scale.INDEX, teacher=L1, blocks=COUNT, positions=TARGET,
                       request=prior["request"], inherited=base["manifest"], audit=base["verification"],
                       inherited_blocks=OLD, hardware=mx.device_info().get("device_name"),
                       mlx=mx.__version__, driver=digest(Path(__file__)),
                       generator=digest(Path(scale.cache.__file__)))


def check_extension(prior, full, proof):
    """Keep all earlier labels byte-identical and every new block distinct."""
    items = full["shards"]
    tests = proof["checks"]
    if (len(items) != COUNT or len(tests) != COUNT or items[:OLD] != prior["shards"]
            or any(full[k] != v for k, v in prior.items() if k != "shards")
            or len({s["sha256"] for s in items}) != COUNT):
        raise ValueError("Changed or repeated block")
    for i, (row, audit) in enumerate(zip(items, tests, strict=True)):
        if (row["index"] != i or row["file"] != f"shard{i:03d}.npz" or row["rows"] != BLOCK
                or row["teacher"] != L1 or row["request"] != prior["request"]
                or row["bytes"] <= 0 or not 0 < row["seconds"] <= row["preparation_s"] < math.inf
                or audit["file"] != row["file"] or audit["rows"] != BLOCK or audit["checked"] != 256
                or audit["flips"] != 0 or not 0 <= audit["max_error"] <= 1e-5):
            raise ValueError(f"Invalid label receipt for block {i}")
    return dict(positions=TARGET, new_labels=(COUNT-OLD)*BLOCK, checked=sum(t["checked"] for t in tests),
                max_error=max(t["max_error"] for t in tests), compressed_bytes=sum(s["bytes"] for s in items),
                new_bytes=sum(s["bytes"] for s in items[OLD:]),
                new_teacher_s=sum(s["seconds"] for s in items[OLD:]),
                new_preparation_s=sum(s["preparation_s"] for s in items[OLD:]))


def run(work):
    folder = work/"v65/inputs"
    guard(work, folder)
    prior, request = plan(work)
    folder.mkdir(parents=True, exist_ok=True)
    save(folder/"request.json", request)
    live = scale.Progress(folder, TARGET, SEED)

    def stop():
        guard(work, folder)
        if live.last is not None:
            live.publish()

    live.phase("checking")
    cache = work/"v63/scale-cache"
    rev2_scale_pair.verify_inputs(cache, request["inherited"], scale.INDEX,
                                  request["audit"], "metal", stop, blocks=OLD)
    stop()
    manifest, receipt = scale.prepare(work, COUNT, stop, live.phase)
    result = check_extension(prior, read(manifest), read(receipt))
    stop()
    done = dict(request=digest(folder/"request.json"), manifest=digest(manifest),
                verification=digest(receipt), **result)
    save(folder/"completed.json", done)
    live.phase("prepared")
    return done


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--execute", action="store_true", help="Generate and audit the remaining training blocks")
    args = parser.parse_args()
    root = args.work.resolve()
    print(run(root) if args.execute else plan(root)[1], flush=True)
