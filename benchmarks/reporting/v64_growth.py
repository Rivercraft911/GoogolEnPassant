"""Measure time, imitation and actual play after switching from one traversal to two."""

import argparse
from functools import partial
import math
from pathlib import Path

import chess
import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_dev_checks as panels, v64_endpoints as dev
from benchmarks.evaluation.rev2_matches import DRAWS, SEED, digest, read, save
from benchmarks.reporting.rev2_comparison import paired
from benchmarks.reporting.rev2_endpoint_games import paired_change
from benchmarks.reporting.v64_endpoints import RESULTS, RIVALS, baseline
from benchmarks.reporting.v64_panels import summarize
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


def games(work, seed, fits, stop):
    from benchmarks.evaluation.rev2_league import RIVALS as release, opening_book

    starts, sha, families = opening_book(work, "final")
    prior = read(check(RESULTS/"v63-endpoint-games.json", baseline()["sources"]["games"]))
    if (sha, len(families), len(set(families))) != (prior["openings"], prior["starts"], prior["families"]):
        raise ValueError("Changed development starts")
    root = work/"v64/scale-eval/matches"/str(seed)
    records, direct, arrays, changes = {}, {}, {}, {}
    for name, player in fits.items():
        def match(dest, weights, expected):
            stop()
            print(dest.name, flush=True)
            dev.play(player.weights, weights, starts, dest, stop)
            return dev.verify(dest, check(starts, sha), dest/"pooled", player, expected, families, stop)

        records[name] = {}
        key = "10m" if name == "control" else f"growth-{name}"
        for rival in RIVALS:
            path, stamp = release[rival]
            records[name][rival], arrays[name, rival] = match(root/f"{key}-vs-{rival}", check(work/path, stamp),
                                                               stamp)
        if name != "control":
            ref = fits["control"]
            direct[name], _ = match(root/f"{key}-vs-book-10m", ref.weights, ref)
            changes[name] = {r: paired_change(arrays[name, r], arrays["control", r], families) for r in RIVALS}
    return dict(openings=sha, starts=len(families), families=len(set(families)), group_plies=4, cap=dev.CAP,
                bootstrap_seed=SEED, bootstrap_replicates=DRAWS, scores=records, direct=direct, changes=changes)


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
    cache = work/"v64/scale-eval"
    cache.mkdir(parents=True, exist_ok=True)
    boards = {}
    sample, losses = dev.losses(work, cache, fits, stop, by_board=boards)
    if sample["boards"] != baseline()["boards"] or sample["panel"] != baseline()["panel"]:
        raise ValueError("Different scaling panel")
    checks = panels.panels(work)
    protocol = dict(sources=panels.SOURCES, evaluator=digest(Path(panels.__file__)), device="cpu",
                    mlx=mx.__version__, numpy=np.__version__, chess=chess.__version__)
    reports, changes, cases = {}, {}, {}
    for name, player in fits.items():
        stop()
        raw, cases[name] = panels.score(player.weights.parent, player.row, checks, cache/"panels", protocol)
        reports[name] = dict(**player.sources, positions=player.row["positions"], params=player.row["params"],
                             weights=player.row["weights_sha256"], **losses[name], panels=summarize(cases[name]),
                             checks={k: raw[k]["sha256"] for k in checks})
        if name != "control":
            changes[name] = {k: paired([x], [cases["control"][k]]) for k, x in cases[name].items()}
            changes[name]["kl"] = paired([boards[name]], [boards["control"]])
    results = games(work, seed, fits, stop)
    stop()
    return dict(role="development", seed=seed, study=digest(root/"study.json"), pricing=timing,
                fits=reports, comparisons=changes, panel=sample, protocol=protocol, games=results)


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
