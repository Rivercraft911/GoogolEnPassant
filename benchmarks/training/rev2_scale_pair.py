"""Prepare the 30M fresh and replay comparison locally. No updates, uploads or cloud calls."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import BLOCK, check
from benchmarks.data.rev2_scale_cache import TRAIN_DEV, verify_file
from benchmarks.evaluation.rev2_matches import L1, digest, read, save

BLOCKS = 60
BATCH = 512


def visits(shards, passes):
    """Expand verified, unique inputs only after checking the budget of one pass."""
    keys = [item["sha256"] for item in shards]
    if type(passes) is not int or passes < 1 or not shards or len(keys) != len(set(keys)):
        raise ValueError("Expected positive passes over distinct source blocks")
    if any(s["rows"] < 1 for s in shards) or (passes > 1 and len({s["rows"] for s in shards}) != 1):
        raise ValueError("Use equal full blocks for replay")
    return [s.copy() for _ in range(passes) for s in shards]


def verify_inputs(folder, manifest_sha256, selection, receipt_sha256, device, guard, *, blocks=None):
    """Bind the source index, the teacher audit and the files the optimizer will read."""
    count = BLOCKS if blocks is None else blocks
    if type(count) is not int or count <= 0:
        raise ValueError("Expected a positive block count")
    manifest = folder / f"manifest{count}.json"
    audit = folder / f"verified{count}-{device}.json"
    raw = read(check(manifest, manifest_sha256))
    proof = read(check(audit, receipt_sha256))
    request = read(check(folder / "request.json", raw["request"]))
    check(folder / "dev.npz", TRAIN_DEV)
    base = dict(format=1, selection=selection, teacher=L1, dev=TRAIN_DEV, batch=64)
    if any(doc.get(k) != v for k, v in base.items() for doc in (raw, request)):
        raise ValueError("Different selection, teacher or development set")
    if (proof["manifest"] != manifest_sha256 or proof["device"] != device
            or len(proof["checks"]) != count or len(raw["shards"]) != count):
        raise ValueError("Missing or different teacher audit")
    for i, (item, test) in enumerate(zip(raw["shards"], proof["checks"], strict=True)):
        guard()
        name = f"shard{i:03d}.npz"
        if (item["index"] != i or item["file"] != name or item["rows"] != BLOCK
                or item["request"] != raw["request"] or item["teacher"] != L1
                or test["file"] != name or test["rows"] != BLOCK or test["checked"] != min(256, BLOCK)
                or test["flips"] or not 0 <= test["max_error"] <= 1e-5):
            raise ValueError("Changed input order, row count or teacher comparison")
        verify_file(folder / name, item)
    return raw


def pair(shards, size, seed):
    """The index of the visit determines its permutation, even when rows repeat."""
    if (size not in ("book", "blunder") or type(seed) is not int or seed < 0 or len(shards) != BLOCKS
            or BLOCKS % 3 or any(s["rows"] != BLOCK or s["index"] != i for i, s in enumerate(shards))):
        raise ValueError("Expected one complete comparison")
    orders = []
    for i in range(BLOCKS):
        order = np.random.default_rng([seed, i]).permutation(BLOCK).astype(np.int32)
        orders.append(hashlib.sha256(order.tobytes()).hexdigest())
    common = dict(size=size, seed=seed, variant="echo", batch=BATCH, warmup=256, blend=.8,
                  optimizer="muon", precision="bf16", positions=BLOCKS * BLOCK,
                  steps=BLOCKS * math.ceil(BLOCK / BATCH), snapshots=[i * BLOCKS * BLOCK // 3 for i in (1, 2)])
    arms = {}
    for arm, passes in (("fresh", 1), ("replay", 3)):
        source = shards[:BLOCKS // passes]
        seq = visits(source, passes)
        arms[arm] = dict(passes=passes, fresh_rows=len(source) * BLOCK,
                         blocks=[s["index"] for s in seq], bytes=sum(s["bytes"] for s in source))
    return dict(common=common, order_sha256=orders, arms=arms, numpy=np.__version__)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--size", choices=("blunder", "book"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", choices=("metal", "cpu"), required=True, help="Device that ran the audit")
    p.add_argument("--selection", required=True)
    p.add_argument("--manifest", required=True, help="Digest of the 60-block manifest")
    p.add_argument("--receipt", required=True, help="Digest of the matching teacher audit")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    folder = a.work / "v63/scale-cache"

    def guard():
        if (folder/"STOP").exists() or (folder.parent/"control/STOP").exists():
            raise SystemExit("Stop requested")

    guard()
    raw = verify_inputs(folder, a.manifest, a.selection, a.receipt, a.device, guard)
    plan = pair(raw["shards"], a.size, a.seed)
    plan.update(selection=a.selection, teacher=L1, dev=raw["dev"], manifest=a.manifest,
                audit=a.receipt, device=a.device)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save(a.out, plan)
    print(a.out.name, digest(a.out), "steps per fit", plan["common"]["steps"])


if __name__ == "__main__":
    main()
