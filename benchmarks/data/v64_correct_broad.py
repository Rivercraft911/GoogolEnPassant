"""Screen shared Book and L1 moves with absent scores or large archive gaps."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import BLOCK
from benchmarks.data.v64_correct import (BASE, FIELDS, cpu, exposed, families, guard, index,
                                        load, parent, root, source, store)
from benchmarks.evaluation.rev2_matches import digest, read
from benchmarks.evaluation.v64_correct import BUDGETS, from_slot, run_grades, verified
from benchmarks.reporting.v64_correct_audit import score
from benchmarks.training.v64_correct import (EDITS, PANEL, POSITIONS, check_data, concatenate,
                                            random_rows, select)


TRAIN = (12, 13, 14, 15)
EVAL = (16, 17)
SAMPLE = 16_384
SEED = 640221


def proposal_mask(scores, teacher):
    fav = scores[np.arange(len(scores)), teacher.argmax(1)]
    return (fav < 0) | (scores.max(1)-fav > .10)


def extract(work, shard, prior):
    from benchmarks.training.rev2 import load_inputs, load_model
    from benchmarks.training.rev2_adapt import predict

    guard(work)
    folder = root(work, True)/"samples"
    folder.mkdir(exist_ok=True, parents=True)
    target = folder/f"{shard:03d}.npz"
    path, stamp = source(work, shard)
    n = SAMPLE if shard in TRAIN else SAMPLE//4
    spec = dict(seed=SEED, source=stamp, shard=shard, parent=BASE, size=n)
    if target.with_suffix(".json").exists():
        report = read(target.with_suffix(".json"))
        if any(report.get(k) != v for k, v in spec.items()) or digest(target) != report["sha256"]:
            raise ValueError("Sample identity changed")
        return
    rng = np.random.default_rng([SEED, shard])
    with np.load(path) as raw:
        x, aux, teacher, scores = [raw[k] for k in ("x", "aux", "teacher", "score")]
        trigger = np.flatnonzero(proposal_mask(scores, teacher))
        keys = families(x[trigger], aux[trigger])
        pool = trigger[~exposed(prior, keys)]
        if len(pool) < n:
            raise ValueError("Too few unseen proposal rows")
        ids = rng.choice(pool, n, replace=False)
        data = dict(x=x[ids], aux=aux[ids], teacher=teacher[ids], score=scores[ids], m=raw["m"][ids],
                    source_row=ids, shard=np.full(n, shard, dtype=np.int32), late=(x[ids] != 0).sum(1) <= 12)
    del x, aux, teacher, scores
    data["family"] = families(data["x"], data["aux"])
    for name, field in zip(FIELDS, load_inputs(path, BLOCK, .8), strict=True):
        if name not in data:
            data[name] = np.asarray(field)[ids]
    check_data(data, n)
    features = {k: data[k].astype(np.int32) for k in ("x", "aux", "m")}
    features["legal"] = data["legal"]
    data["book"] = predict(load_model(parent(work)), features, check=lambda: guard(work)).argmax(1)
    shared = data["book"] == data["teacher"].argmax(1)
    details = dict(trigger=len(trigger), unseen=len(pool), shared=int(shared.sum()))
    store(target, data, dict(**spec, **details))
    print("Block", shard, details, flush=True)


def stage(work, shard, data, ids, budget, *, run):
    """Make both moves face the same budget. The deeper judge sees only first-stage wins."""
    from benchmarks.reporting.rev2_scale_labels import rebuild

    guard(work)
    directory = root(work, True)
    out = directory/f"grades/{shard:03d}-{budget}"
    slots = dict(archive=data["score"].argmax(1), book=data["book"])
    info = dict(shard=shard, sample=digest(directory/f"samples/{shard:03d}.npz"), parent=BASE)
    if run:
        run_grades(work, out, info, data, slots, ids.tolist(), budgets=(budget,))
    spec, rows = verified(out)
    if (spec["budgets"] != [budget] or spec["ids"] != ids.tolist()
            or any(spec.get(k) != v for k, v in info.items())):
        raise ValueError("Inconsistent staged grades")
    delta = np.empty(len(ids))
    for j, (i, row) in enumerate(zip(ids, rows, strict=True)):
        if j % 64 == 0:
            guard(work)
        board = rebuild(data["x"][i], data["aux"][i])
        moves = {k: from_slot(data, i, int(v[i]), board).uci() for k, v in slots.items()}
        if row["choices"] != moves or row["row"] != int(data["source_row"][i]):
            raise ValueError("Incorrect candidate")
        values = {k: score(row["grades"][move][0]) for k, move in moves.items()}
        delta[j] = values["archive"] - values["book"]
    return ids[np.rint(2000*delta) >= 200], digest(out/"verified.json")


def eligible(work, shard, data, *, run=False):
    teacher = data["teacher"].argmax(1)
    ids = np.flatnonzero(data["book"] == teacher)
    if not proposal_mask(data["score"], data["teacher"]).all():
        raise ValueError("Changed correction trigger")
    if shard in EVAL:
        if run:
            raise ValueError("Development rows must never be graded for label selection")
        return ids, {}
    if shard not in TRAIN:
        raise ValueError("Unexpected training shard")
    report = {"shared": len(ids)}
    for budget in BUDGETS:
        ids, sha = stage(work, shard, data, ids, budget, run=run)
        report[str(budget)] = dict(accepted=len(ids), sha256=sha)
    return ids, report


def prepare(work, test=False):
    guard(work)
    cpu()
    folder = root(work, True)
    omitted = root(work)/"omitted.json"
    if not read(omitted)["enough_labels"]:
        raise ValueError("Independent label supply check failed")
    shards = EVAL if test else TRAIN
    seed = 640225 if test else 640222
    count, background = PANEL if test else (EDITS, POSITIONS)
    path = folder/("eval.npz" if test else "train.npz")
    samples = {str(i): digest(folder/f"samples/{i:03d}.json") for i in shards}
    spec = dict(parent=BASE, seed=seed, inputs=samples, selected=count, background=background,
                omitted=digest(omitted))
    if path.with_suffix(".json").exists():
        report = read(path.with_suffix(".json"))
        if any(report[k] != v for k, v in spec.items()) or digest(path) != report["sha256"]:
            raise ValueError("Changed correction data")
        return path
    rng = np.random.default_rng(seed)
    items, reports = [], {}
    for shard in shards:
        guard(work)
        data = load(folder/f"samples/{shard:03d}.npz")
        ids, info = eligible(work, shard, data)
        items.append(select(data, ids))
        reports[str(shard)] = dict(available=len(ids), **info)
    pool = concatenate(items)
    if len(pool["x"]) < count or len(np.unique(pool["family"])) != len(pool["x"]):
        raise ValueError("Insufficient distinct positions")
    selected = select(pool, rng.choice(len(pool["x"]), count, replace=False))
    excluded = selected["family"][:0] if test else selected["family"]
    ordinary = random_rows(work, shards, background, rng, excluded, broad=True)
    result = concatenate([selected, ordinary])
    check_data(result, count+background)
    overlap = len(result["x"])-len(np.unique(result["family"]))
    if (overlap and not test) or exposed(index(work), result["family"]).any():
        raise ValueError("Repeated or previously trained positions")
    excluded_files = [root(work)/"train.npz", root(work)/"eval.npz"]
    if test:
        excluded_files.append(folder/"train.npz")
    for earlier in excluded_files:
        if np.intersect1d(load(earlier)["family"], result["family"]).size:
            raise ValueError("Reused earlier position")
    t = selected["teacher"].argmax(1)
    stats = dict(omitted_count=int((selected["score"][np.arange(count), t] < 0).sum()),
                 changed_count=int((t != selected["target"].argmax(1)).sum()),
                 late_selected=int(selected["late"].sum()), late_ordinary=int(ordinary["late"].sum()),
                 overlapping_cases=overlap)
    store(path, result, dict(**spec, reports=reports, **stats))
    print(path.name, stats, flush=True)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--shards", type=int, choices=TRAIN+EVAL, nargs="+", required=True)
    p.add_argument("--grade", action="store_true")
    args = p.parse_args()
    cpu()
    guard(args.work)
    if not read(root(args.work)/"omitted.json")["enough_labels"]:
        raise ValueError("Independent supply check failed")
    prior = index(args.work)
    for shard in args.shards:
        extract(args.work, shard, prior)
        if args.grade:
            data = load(root(args.work, True)/f"samples/{shard:03d}.npz")
            _, report = eligible(args.work, shard, data, run=True)
            print(shard, report, flush=True)


if __name__ == "__main__":
    main()
