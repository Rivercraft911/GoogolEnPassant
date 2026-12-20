"""Copy selected, already committed Book states from the current training log stream."""

import argparse
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.training import v64_forks as forks, v64_scale as scale


WINDOWS = {30: (10, 20), 60: (30, 40)}


def blocks(donor):
    """The smaller player's prefix is permanent. Retain the others before rotation."""
    return {i for m in WINDOWS[donor] for i in range(3*m//2, 2*m+1) if i > 3*WINDOWS[donor][0]//2}


def storage(work, seed, donor):
    run, _ = scale.stages(work/"v64/scale", seed, donor)
    return run, work/"v64/merge"/run.name


def validate(doc, request, seed, donor, block):
    spec = doc["spec"]
    if (block not in blocks(donor) or request["device"] != "metal" or request["selection"] != scale.INDEX
            or request["positions"] != donor*1_000_000 or request["seed"] != seed
            or spec["seed"] != seed or spec["positions"] != request["positions"]
            or spec["size"] != "book" or spec["params"] != scale.WEIGHTS or spec["passes"] != 2
            or spec["optimizer"] != "muon" or spec["precision"] != "bf16"
            or spec["batch"] != scale.BATCH or spec["variant"] != "echo" or spec["blend"] != .8
            or spec["warmup"] != scale.WARMUP or spec["prefix_blocks"] != 3*donor//2
            or block > spec["prefix_blocks"] or len(doc["curve"]) != block
            or doc["state"] != f"state-{(block-1)%2}.safetensors"
            or doc["curve"][-1]["positions"] != block*scale.BLOCK or doc["curve"][-1]["step"] != block*977):
        raise ValueError("Unexpected stable checkpoint")


def archive(work, seed, donor, block):
    source, root = storage(work, seed, donor)
    scale.guard(work, root)
    request = source/"request.json"
    inputs = read(request)
    path = root/f"block-{block:03d}.safetensors"
    receipt = path.with_suffix(".json")
    if not receipt.exists():
        then = monotonic()
        doc = read(source/"progress.json")
        validate(doc, inputs, seed, donor, block)
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp:
            local = Path(tmp)/path.name
            shutil.copyfile(source/doc["state"], local)
            if digest(local) != doc["sha256"]:
                raise ValueError("Rotated training state")
            if not path.exists():
                path.hardlink_to(local)
        if path.is_symlink() or digest(path) != doc["sha256"]:
            raise ValueError("Existing copy differs")
        save(receipt, dict(request=digest(request), progress=doc, copy_s=monotonic()-then))
    row = read(receipt)
    validate(row["progress"], inputs, seed, donor, block)
    if (row["request"] != digest(request) or row["progress"]["sha256"] != digest(path)
            or path.is_symlink() or not 0 < row["copy_s"] < float("inf")):
        raise ValueError("Invalid saved state")
    return path, row


def event(line, source):
    fields = line.split()
    if len(fields) < 5 or fields[0] != source.name or fields[4] != "boards/s":
        return None
    block, remainder = divmod(int(fields[1]), scale.BLOCK)
    if remainder or int(fields[2]) != block*977 or block < 1:
        raise ValueError("Malformed training event")
    return block


def record(work, seed, donor, stream):
    """Drain the whole pipe even on copy failure so the original fit can finish."""
    source, _ = storage(work, seed, donor)
    wanted = blocks(donor)
    optional = WINDOWS[donor][-1]
    failed = False
    for line in stream:
        print(line, end="", flush=True)
        try:
            block = event(line, source)
            if block not in wanted:
                continue
            if block == 3*optional//2:
                forks.capture(work, seed, optional)
            path, row = archive(work, seed, donor, block)
            print("Retained", path.name, row["progress"]["sha256"], flush=True)
        except (Exception, SystemExit) as exc:
            failed = True
            print("Copy failed", exc, file=sys.stderr, flush=True)
    return not failed


def main():
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--donor", required=True, type=int, choices=tuple(WINDOWS))
    p.add_argument("--seed", type=int, default=6411)
    args = p.parse_args()
    if not record(args.work.resolve(), args.seed, args.donor, sys.stdin):
        raise SystemExit("At least one diagnostic state could not be saved")


if __name__ == "__main__":
    main()
