"""Run the smaller Echo on exactly the inputs and schedules of the local Book."""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import v64_endpoints as dev
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting.rev2_endpoints import PARAMS, finished as check_schedule
from benchmarks.training import rev2, rev2_prefix, rev2_scale_pair, v64_scale as scale
from benchmarks.training.rev2_confirm import trainer_lock


SEED = 6411
COMMON = ("variant", "inference", "seed", "passes", "positions", "steps", "batch", "warmup",
          "optimizer", "precision", "mlx", "numpy", "blend", "shards", "dev_sha256", "prefix_blocks")


def folders(work, budget):
    if budget not in scale.BUDGETS:
        raise ValueError("Expected a completed local Book budget")
    base = work/"v64/scale"
    book, _ = scale.stages(base, SEED, budget)
    return book, base/f"blunder-{SEED}-{budget}m"


def plan(work, budget, earlier):
    location, out = folders(work, budget)
    book = dev.finished(work, location)
    source = read(location/"request.json")
    i = scale.BUDGETS.index(budget)
    if (book.seed != SEED or book.millions != budget or source["code"] != scale.trainer_hashes()
            or book.row["mlx"] != mx.__version__ or book.row["numpy"] != np.__version__
            or source["hardware"] != mx.device_info().get("device_name")
            or (earlier is None) != (i == 0)
            or earlier is not None and (earlier.millions != scale.BUDGETS[i-1]
                                        or earlier.row["size"] != "blunder" or earlier.seed != SEED)):
        raise ValueError("Different source model, device, software or predecessor")
    spec = dict(seed=SEED, size="blunder", params=PARAMS["blunder"], book=book.identity(),
                parent=earlier.identity() if earlier else None, script=digest(Path(__file__)),
                code=source["code"], hardware=source["hardware"], selection=scale.INDEX)
    return out, book, spec


def matched(book, row, earlier):
    """Check every shuffle, including inherited rows. A common seed alone is insufficient."""
    if (book["size"] != "book" or row["size"] != "blunder" or row["params"] != PARAMS["blunder"]
            or any(row[k] != book[k] for k in COMMON)
            or any(row.get(k) is not None for k in ("arm", "teacher_adjustment", "labels_sha256", "auxiliary"))
            or len(row["curve"]) != len(book["curve"]) or row["prefix_blocks"] != rev2_prefix._split(row)
            or any(a["order"] != b["order"] for a, b in zip(row["curve"], book["curve"], strict=True))
            or any(not 0 < r["train_s"] < np.inf or not np.isfinite(r["mean_batch_loss"]).all()
                   for r in row["curve"])):
        raise ValueError("Unmatched model, training history or permutation")
    if earlier is None:
        if "share_from" in row or "share_from" in book:
            raise ValueError("First fit must start from initialization")
        return []
    parent = earlier.row
    split = parent["prefix_blocks"]
    before = parent["curve"][:split]
    share = dict(model_sha256=earlier.sources["metadata"], state_sha256=before[-1]["prefix_state_sha256"],
                 positions=before[-1]["positions"], steps=before[-1]["step"])
    if (row.get("share_from") != share or row["curve"][:split] != before
            or any(share[k] != book["share_from"][k] for k in ("positions", "steps"))):
        raise ValueError("Wrong pre-decay inheritance")
    return before


def finish(out, book, request, earlier, *, publish=False):
    meta = out/"model.json"
    row = read(meta)
    cursor = read(out/"progress.json")
    curve = row["curve"]
    if (read(out/"request.json") != request or any(row.get(k) != v for k, v in cursor["spec"].items())
            or curve != cursor["curve"] or cursor["state"] != f"state-{(len(curve)-1)%2}.safetensors"):
        raise ValueError("Changed Blunder request or final state")
    check(out/cursor["state"], cursor["sha256"])
    shared = matched(book.row, row, earlier)
    rev2_prefix.validate(out, cursor["spec"], curve, shared)
    pin = dict(metadata=digest(meta), seed=SEED, weights=row["weights_sha256"])
    weights = check_schedule(out, "blunder", book.millions, pin, book.row["shards"])
    done = dict(request=digest(out/"request.json"), model=pin["metadata"],
                new_visits=(len(curve)-len(shared))*scale.BLOCK,
                train_s=sum(r["train_s"] for r in curve[len(shared):]), dev=row["dev"])
    if publish:
        save(out/"completed.json", done)
    if read(out/"completed.json") != done:
        raise ValueError("Different completion record")
    sources = dict(metadata=pin["metadata"], completion=digest(out/"completed.json"),
                   **{k: book.sources[k] for k in ("manifest", "verification")})
    return dev.Fit(weights, row, sources)


def cohort(work, through):
    folders(work, through)
    pairs = {}
    earlier = None
    for m in scale.BUDGETS:
        dev.guard(work)
        out, book, spec = plan(work, m, earlier)
        earlier = finish(out, book, spec, earlier)
        pairs[m] = (book, earlier)
        if m == through:
            break
    return pairs


def run(work, budget):
    i = scale.BUDGETS.index(budget)
    prev = scale.BUDGETS[i-1] if i else None
    earlier = cohort(work, prev)[prev][1] if prev else None
    out, book, request = plan(work, budget, earlier)
    live = scale.Progress(out, budget*1_000_000, SEED)

    def stop():
        scale.guard(work, out)
        if live.last is not None:
            live.publish()

    stop()
    if (out/"completed.json").is_file():
        finish(out, book, request, earlier)
        print("Already verified", out.name)
        return
    out.mkdir(parents=True, exist_ok=True)
    save(out/"request.json", request)
    frozen = work/"v63/scale-cache"
    blocks = 2*budget
    live.phase("audit")
    rev2_scale_pair.verify_inputs(frozen, book.sources["manifest"], scale.INDEX,
                                  book.sources["verification"], "metal", stop, blocks=blocks)
    live.phase("training")
    rev2.fit(frozen/f"manifest{blocks}.json", frozen/"dev.npz", out, size="blunder",
             variant="echo", seed=SEED, positions=budget*1_000_000, blend=.8, batch=scale.BATCH,
             warmup=scale.WARMUP, share_plateau=True, check=stop, on_batch=live.batch,
             share_from=earlier.weights.parent if earlier else None)
    stop()
    finished = finish(out, book, request, earlier, publish=True)
    live.phase("finished")
    print("Completed", out.name, finished.identity(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--budget", choices=scale.BUDGETS, type=int, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    print("Matched Blunder", args.budget, "million positions", folders(work, args.budget)[1], flush=True)
    if args.execute:
        with trainer_lock(work):
            mx.set_default_device(mx.gpu)
            mx.set_cache_limit(550*2**20)
            run(work, args.budget)


if __name__ == "__main__":
    main()
