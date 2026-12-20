"""Measure time, imitation and actual play after switching from one traversal to two."""

import argparse
from functools import partial
import math
from pathlib import Path

import mlx.core as mx

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import v64_endpoints as dev
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting.v64_variants import evaluate
from benchmarks.training import v64_growth as fit


def checked_player(root, name, spec, early, donor):
    folder = root/name
    request = read(folder/"request.json")
    meta = folder/"model.json"
    record = read(meta)
    progress = read(folder/"progress.json")
    n = len(spec["shards"])
    curve = record["curve"]
    fit.compatible(early, spec)
    if (request != dict(spec=spec, phase=2, through=n, early=digest(root/"early/progress.json"))
            or progress["spec"] != spec or progress["curve"] != curve
            or any(record[k] != v for k, v in spec.items())
            or len(curve) != n or curve[:fit.SWITCH] != early["curve"]
            or spec["shards"] != donor["shards"][:n]
            or any(a["order"] != b["order"] for a, b in zip(curve, donor["curve"][:n], strict=True))
            or curve[-1]["positions"] != spec["positions"] or curve[-1]["step"] != spec["steps"]
            or not math.isclose(record["train_s"], sum(r["train_s"] for r in curve))):
        raise ValueError("Different recipe, depth change, orders or final step")
    fit.check_curve(spec, curve)
    weights = check(folder/"model.safetensors", record["weights_sha256"])
    return dev.Fit(weights, record, dict(metadata=digest(meta), progress=digest(folder/"progress.json")))


def players(work, root, seed):
    def main(budget):
        folder, _ = fit.stages(work/"v64/scale", seed, budget)
        return dev.finished(work, folder)

    control, long = main(10), main(30)
    dev.cohort(long, [control])
    study = read(root/"study.json")
    expected = dict(seed=seed, donor=long.identity(), control=control.identity(),
                    script=digest(Path(fit.__file__)), trainer=fit.trainer_hashes(),
                    selections=fit.INDEX, mlx=mx.__version__)
    if study != expected:
        raise ValueError("Changed control, training code or donor")
    plan = check(work/"v63/scale-cache/manifest60.json", long.sources["manifest"])
    early = read(root/"early/progress.json")
    fits = {"control": control}
    for n, key in zip(fit.GOALS, ("matched", "extra"), strict=True):
        spec = fit.setup(seed, n, fit.BATCH, fit.WARMUP, fit.BLOCK, plan)
        spec["init"] = control.row["init"]
        if key == "matched" and spec != early["spec"]:
            raise ValueError("Different initial schedule")
        fits[key] = checked_player(root, key, spec, early, long.row)
    if len({p.row["weights_sha256"] for p in fits.values()}) != len(fits):
        raise ValueError("Duplicate player")
    return fits, read(plan)["shards"]


def costs(fits, manifest):
    """Charge each fit for its full data and count shared work once in totals."""
    prices = {}
    for key, player in fits.items():
        row = player.row
        shards, curve = row["shards"], row["curve"]
        if any(a["sha256"] != b["sha256"] or a["rows"] != b["rows"]
               for a, b in zip(shards, manifest[:len(shards)], strict=True)):
            raise ValueError("Cannot price differently labeled data")
        seconds = [item["seconds"] for item in manifest[:len(shards)]]
        if any(not 0 < t < math.inf for t in seconds + [r["train_s"] for r in curve]):
            raise ValueError("Invalid speed measurement")
        phases = {}
        for depth in (1, 2):
            chunks = [(block["rows"], event["train_s"])
                      for block, event in zip(shards, curve, strict=True)
                      if event.get("passes", 2) == depth]
            if not chunks:
                continue
            n, s = map(sum, zip(*chunks))
            rates = [boards/sec for boards, sec in chunks]
            phases[str(depth)] = dict(positions=n, seconds=s, rate=n/s, min_rate=min(rates), max_rate=max(rates))
        if sum(p["positions"] for p in phases.values()) != row["positions"]:
            raise ValueError("Missing visits")
        student = sum(p["seconds"] for p in phases.values())
        labels = sum(seconds)
        passes = sum(int(k)*p["positions"] for k, p in phases.items())
        prices[key] = dict(phases=phases, positions=row["positions"], label_s=labels, train_s=student,
                           combined_s=student+labels, traversals=passes, block_applications=4*passes)
    base = prices["control"]["combined_s"]
    for data in prices.values():
        ratio = data["combined_s"]/base
        data.update(relative_cost=ratio, within_five_percent=.95 <= ratio <= 1.05)
    shared = prices["matched"]["phases"]["1"]
    if shared != prices["extra"]["phases"]["1"]:
        raise ValueError("Expected a common one-pass phase")
    total = prices["matched"]["train_s"]+prices["extra"]["train_s"]-shared["seconds"]
    visits = prices["matched"]["positions"]+prices["extra"]["positions"]-shared["positions"]
    return dict(standalone=prices, extra_training_s=total, extra_visits=visits, extra_labels=0)


def guard(work, root):
    dev.guard(work)
    fit.guard(work, root)


def run(work, seed):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    root = work/"v64/growth"/str(seed)
    stop = partial(guard, work, root)
    stop()
    fits, manifest = players(work, root, seed)
    timing = costs(fits, manifest)
    result = evaluate(work, seed, fits, stop, "growth")
    return dict(study=digest(root/"study.json"), pricing=timing, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=6411)
    args = parser.parse_args()
    work = args.work.resolve()
    report = run(work, args.seed)
    out = work/"v64/scale-eval"/f"book-{args.seed}-growth.json"
    save(out, report)
    print(out, digest(out))


if __name__ == "__main__":
    main()
