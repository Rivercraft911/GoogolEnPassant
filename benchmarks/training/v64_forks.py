"""Preserve verified plateau states from the live series for optional shorter cooldowns."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.training.v64_scale import BATCH, BLOCK, INDEX, WARMUP, WEIGHTS, guard, stages


DONORS = {2: 10, 4: 10, 8: 10, 20: 30, 40: 60}


def directories(work, seed, budget):
    donor, _ = stages(work/"v64/scale", seed, DONORS[budget])
    return donor, work/"v64/forks"/f"book-{seed}-{budget}m"


def validate(doc, request, seed, budget):
    spec, curve = doc["spec"], doc["curve"]
    parent = DONORS[budget]
    split = 3*budget//2
    expected = dict(seed=seed, size="book", variant="echo", blend=.8, batch=BATCH, passes=2,
                    warmup=WARMUP, params=WEIGHTS, optimizer="muon", precision="bf16",
                    positions=parent*1_000_000, steps=parent*2*977)
    if (request["selection"] != INDEX or request["seed"] != seed
            or request["positions"] != expected["positions"] or request["device"] != "metal"
            or any(spec.get(k) != v for k, v in expected.items())
            or len(curve) != split or len(spec["shards"]) != parent*2
            or doc["state"] != f"state-{(split-1)%2}.safetensors"
            or curve[-1]["step"] != split*977 or curve[-1]["positions"] != split*BLOCK
            or split > spec["prefix_blocks"]):
        raise ValueError("Wrong donor recipe, split or state")
    return split


def capture(work, seed, budget):
    donor, root = directories(work, seed, budget)
    guard(work, root)
    request = read(donor/"request.json")
    receipt = root/"donor.json"
    target = root/"plateau.safetensors"
    if not receipt.exists():
        doc = read(donor/"progress.json")
        validate(doc, request, seed, budget)
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp:
            local = Path(tmp)/"plateau.safetensors"
            shutil.copyfile(donor/doc["state"], local)
            if digest(local) != doc["sha256"]:
                raise ValueError("Rotated checkpoint during capture")
            if not target.exists():
                target.hardlink_to(local)
        if target.is_symlink() or digest(target) != doc["sha256"]:
            raise ValueError("Different existing plateau")
        save(receipt, dict(request=digest(donor/"request.json"), donor=DONORS[budget],
                           millions=budget, progress=doc))
    data = read(receipt)
    split = validate(data["progress"], request, seed, budget)
    if (data["request"] != digest(donor/"request.json") or data["millions"] != budget
            or data["donor"] != DONORS[budget] or target.is_symlink()
            or digest(target) != data["progress"]["sha256"]):
        raise ValueError("Different plateau, request or budget")
    print("Saved", budget, "M schedule at", split*BLOCK, "positions", digest(receipt), flush=True)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--budget", type=int, required=True, choices=tuple(DONORS))
    p.add_argument("--seed", type=int, default=6411)
    args = p.parse_args()
    capture(args.work.resolve(), args.seed, args.budget)


if __name__ == "__main__":
    main()
