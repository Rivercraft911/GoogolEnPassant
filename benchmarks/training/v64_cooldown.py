"""Complete a diagnostic schedule from a retained common prefix, using the original trainer."""

import argparse
from copy import deepcopy
from functools import partial
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np

from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.training import rev2, rev2_prefix, rev2_scale_pair
from benchmarks.training.rev2_confirm import trainer_lock
from benchmarks.training.v64_forks import DONORS, capture, directories
from benchmarks.training.v64_scale import BATCH, BLOCK, INDEX, WARMUP, guard, trainer_hashes


def project(progress, positions):
    """Construct an explicit shorter run cursor only for an equivalent plateau."""
    spec, curve = deepcopy(progress["spec"]), deepcopy(progress["curve"])
    if not 0 < positions < spec["positions"] or not curve:
        raise ValueError("Expected a shorter schedule")
    steps = spec["steps"]
    spec.pop("share_from", None)
    spec.pop("prefix_blocks")
    count, seen = 0, 0
    for part in spec["shards"]:
        count += 1
        seen += part["rows"]
        if seen >= positions:
            break
    if seen != positions:
        raise ValueError("Partial source block")
    spec["shards"] = spec["shards"][:count]
    spec["steps"] = sum((s["rows"]+spec["batch"]-1)//spec["batch"] for s in spec["shards"])
    spec["positions"] = positions
    rev2_prefix.prepare(spec, None, lambda: None)
    if spec["prefix_blocks"] != len(curve):
        raise ValueError("Expected a copy at exactly the cooldown boundary")
    rev2_prefix.check_rates(spec["steps"], steps, spec["warmup"])
    curve[-1]["prefix_state_sha256"] = progress["sha256"]
    return dict(spec=spec, curve=curve, state="prefix.safetensors", sha256=progress["sha256"])


def initialize(plateau, out, boundary):
    """The prefix is read-only. The normal trainer writes separate rotating checkpoints."""
    out.mkdir(exist_ok=True, parents=True)
    path = out/"prefix.safetensors"
    if not path.exists():
        with TemporaryDirectory(dir=out) as temp:
            tmp = Path(temp)/path.name
            shutil.copyfile(plateau, tmp)
            rev2.checked(tmp, boundary["sha256"])
            path.hardlink_to(tmp)
    rev2_prefix.validate(out, boundary["spec"], boundary["curve"], [])
    cursor = out/"progress.json"
    if not cursor.exists():
        save(cursor, boundary)
    saved = read(cursor)
    if saved["spec"] != boundary["spec"]:
        raise ValueError("Different recipe on diagnostic restart")
    rev2_prefix.validate(out, saved["spec"], saved["curve"], boundary["curve"])


def finish(work, seed, budget):
    donor, root = directories(work, seed, budget)
    out, cache = root/"cooldown", work/"v63/scale-cache"
    stop = partial(guard, work, root)
    stop()
    receipt = capture(work, seed, budget)
    captured = read(receipt)
    progress = captured["progress"]
    request = read(rev2.checked(donor/"request.json", captured["request"]))
    metadata = donor/"model.json"
    completion = read(donor/"completed.json")
    original = read(rev2.checked(metadata, completion["model"]))
    if (request["code"] != trainer_hashes() or completion["request"] != captured["request"]
            or request["hardware"] != mx.device_info().get("device_name")
            or original["mlx"] != mx.__version__ or original["numpy"] != np.__version__
            or any(original.get(k) != v for k, v in progress["spec"].items())
            or original["curve"][:len(progress["curve"])] != progress["curve"]):
        raise ValueError("Donor and retained training state do not agree")
    rev2.checked(donor/"model.safetensors", original["weights_sha256"])
    count = DONORS[budget]*2
    rev2_scale_pair.verify_inputs(cache, request["manifest"], INDEX, request["audit"], "metal",
                                  stop, blocks=count)
    manifest = cache/f"manifest{count}.json"
    positions = budget*1_000_000
    boundary = project(progress, positions)
    spec, prefix = boundary["spec"], boundary["curve"]
    if rev2.select(manifest, positions) != (spec["shards"], spec["dev_sha256"]):
        raise ValueError("Diagnostic input order differs")
    save(root/"fork.json", dict(role="development", donor_model=digest(metadata), state=digest(receipt),
                                 budget=budget, seed=seed, positions=positions, code=trainer_hashes(),
                                 split=prefix[-1]["positions"], script=digest(Path(__file__))))
    initialize(root/"plateau.safetensors", out, boundary)
    row = rev2.fit(manifest, cache/"dev.npz", out, size="book", variant="echo",
                   seed=seed, positions=positions, blend=.8, batch=BATCH, warmup=WARMUP,
                   check=stop, share_plateau=True)
    rev2_prefix.validate(out, spec, row["curve"], prefix)
    tail = row["curve"][len(prefix):]
    if row["steps"] != spec["steps"] or len(tail)*BLOCK*4 != positions:
        raise ValueError("Diagnostic cooldown incomplete")
    done = dict(fork=digest(root/"fork.json"), model=digest(out/"model.json"),
                new_visits=len(tail)*BLOCK, train_s=sum(r["train_s"] for r in tail))
    save(root/"finished.json", done)
    print("Completed", budget, "M", done, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--budget", type=int, required=True, choices=tuple(DONORS))
    p.add_argument("--seed", type=int, default=6411)
    args = p.parse_args()
    work = args.work.resolve()
    with trainer_lock(work):
        mx.set_default_device(mx.gpu)
        mx.set_cache_limit(550*2**20)
        finish(work, args.seed, args.budget)


if __name__ == "__main__":
    main()
