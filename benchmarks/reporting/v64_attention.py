"""Evaluate twelve versus six heads on development families outside selection."""
import argparse
from functools import partial
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_matches as arena, v64_endpoints as dev
from benchmarks.evaluation.rev2_league import RIVALS, opening_book
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import v64_extra as extra, v64_geometry as geo, v64_heads as original
from benchmarks.reporting.rev2_endpoint_games import paired_change
from benchmarks.training import v64_attention as study


TRIALS = ("original", "replication", "longer")
RIVALS_TO_PLAY = ("l1", "pawn")


def checked(root, arm, shards):
    folder = root / arm
    spec = study.schedule(arm, shards)
    row, cursor = read(folder / "model.json"), read(folder / "progress.json")
    if (read(folder / "request.json") != spec or cursor["spec"] != spec or cursor["curve"] != row["curve"]
            or cursor["state"] != f"state-{(len(shards)-1)%2}.safetensors"):
        raise ValueError("Mismatched player or progress")
    check(folder / cursor["state"], cursor["sha256"])
    study.geo.verify(spec, row)
    path = check(folder / "model.safetensors", row["weights_sha256"])
    player = dev.Fit(path, row, dict(metadata=digest(folder / "model.json"),
                                    progress=digest(folder / "progress.json")))
    return player, study.load(path)


def check_pair(first, second, trial):
    fields = ("shards", "positions", "blend", "steps", "passes", "warmup", "batch", "seed", "precision")
    long = trial == "longer"
    seed = study.REPEAT if trial == "replication" else study.geo.SEED
    n = 10_000_000 if long else 2_000_000
    if (trial not in TRIALS or any(first[k] != second[k] for k in fields)
            or first["seed"] != seed or first["positions"] != n or first["params"] != study.PARAMETERS[6]
            or second["params"] != study.PARAMETERS[12] or first["passes"] != 2 or first["blend"] != .8
            or first["weights_sha256"] == second["weights_sha256"]
            or [r["order"] for r in first["curve"]] != [r["order"] for r in second["curve"]]):
        raise ValueError("Unmatched training pair")


def load_pair(work, root, trial, shards, control, screen):
    if trial == "original":
        initial = work / "v64/geometry" / str(study.geo.SEED)
        fits, _ = geo.players(work, initial, original.CONTROLS)
        a = fits["reference"]
        b = original.completed(work / "v64/heads" / str(study.geo.SEED), study.heads.OPTIONAL, shards[:4])
        for model, name in ((a, "reference"), (b, study.heads.OPTIONAL)):
            if not model.identity().items() <= screen["fits"][name].items():
                raise ValueError("Discovery weights or cases changed")
        models = [study.geo.load(a.weights), study.heads.load(b.weights)]
    elif trial == "replication":
        (a, x), (b, y) = (checked(root, arm, shards[:4]) for arm in ("six", "twelve"))
        models = [x, y]
    else:
        a = control
        b, y = checked(root, "long", shards)
        models = [study.rev2.load_model(a.weights), y]
    check_pair(a.row, b.row, trial)
    ref = "ordinary" if trial == "longer" else "reference"
    return {ref: a, "twelve": b}, {ref: models[0], "twelve": models[1]}


def matches(work, root, pair, models, openings, stop):
    starts, sha, families = openings
    anchor = next(iter(pair))
    students = {k: arena.load(f.weights) if k == "ordinary" else geo.agent(f, models[k], stop)
                for k, f in pair.items()}
    rivals = {k: arena.load(check(work/RIVALS[k][0], RIVALS[k][1])) for k in RIVALS_TO_PLAY}
    scores, arrays = {}, {}

    def vs(name, first, second):
        stop()
        if first == "ordinary":
            path = work / f"v64/extra-eval/matches/{study.geo.SEED}/10m-vs-{second}"
            row, values = dev.verify(path, check(starts, sha), path/"pooled", pair[first],
                                     RIVALS[second][1], families, stop)
        else:
            other = students[second] if second in pair else rivals[second]
            expected = (pair[first], pair[second] if second in pair else RIVALS[second][1])
            row, values = geo.match(root/"games"/name, students[first], other, starts, sha,
                                    families, stop, expected)
        scores[name], arrays[name] = row, values
        print(root.name, name, row["observed_score_bounds"], flush=True)

    vs("direct", "twelve", anchor)
    for name, key in (("six", anchor), ("twelve", "twelve")):
        for rival in RIVALS_TO_PLAY:
            vs(f"{name}-{rival}", key, rival)
    effects = {r: paired_change(arrays["twelve-"+r], arrays["six-"+r], families) for r in RIVALS_TO_PLAY}
    total = {field: sum(r[field] for r in scores.values()) for field in ("attempted", "completed", "incomplete")}
    if total["attempted"] != 10*len(families):
        raise ValueError("Incomplete match schedule")
    return dict(scores=scores, changes=effects, **total), arrays


def pooled(first, second, families):
    """Average fitted pairs for each start before resampling opening families."""
    keys = {"direct", "six-l1", "six-pawn", "twelve-l1", "twelve-pawn"}
    if set(first) != keys or set(second) != keys:
        raise ValueError("Missing paired scores")
    for group in (first, second):
        for a in group.values():
            if (a.shape != (1, len(families), 2) or not np.isfinite(a).all() or (a < 0).any()
                    or (a > 1).any() or (a[:, :, 0] > a[:, :, 1]).any()):
                raise ValueError("Nonfinite, unordered or unpaired family scores")
    joint = {k: np.concatenate((first[k], second[k])) for k in keys}
    scores = {k: dict(bounds=a.mean((0, 1)).tolist(), **arena.grouped_interval(a.mean(0), families))
              for k, a in sorted(joint.items())}
    changes = {r: paired_change(joint["twelve-"+r], joint["six-"+r], families) for r in RIVALS_TO_PLAY}
    return dict(scores=scores, changes=changes)


def run(work, through):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    root = work / "v64/attention"
    stop = partial(geo.guard, work, root)
    stop()
    design, manifest, shards, control, screen = study.protocol(work)
    root.mkdir(exist_ok=True)
    save(root / "study.json", design)
    _, _, banned, original_families = extra.cohort(work, 60)
    openings = opening_book(work, "extra")
    path, sha, families = openings
    extra.verify_book(arena.book(check(path, sha)), families, original_families)
    if banned["v63/extra/book.json"] != sha:
        raise ValueError("Training exclusions differ")
    cases, samples = {}, {}
    for trial in TRIALS[:TRIALS.index(through)+1]:
        stop()
        dest = root / "evaluation" / trial
        dest.mkdir(parents=True, exist_ok=True)
        pair, models = load_pair(work, root, trial, shards, control, screen)
        a, b = pair.values()
        prices = geo.price({"reference": a, "twelve": b}, read(manifest)["shards"])
        if trial == "original":
            grades = dict(fits={"reference": screen["fits"]["reference"],
                                "twelve": screen["fits"][study.heads.OPTIONAL]},
                          comparisons={"twelve": screen["comparisons"][study.heads.OPTIONAL]},
                          protocol=screen["protocol"])
        else:
            grades = geo.evaluate_models(work, dest, pair, models, stop, anchor=next(iter(pair)))
            if grades["protocol"] != screen["protocol"]:
                raise ValueError("Changed puzzle or conversion protocol")
            if trial == "longer":
                grades["fits"]["reference"] = grades["fits"].pop("ordinary")
                previous = read(work / f"v64/scale-eval/book-{a.seed}-10m.json")
                if grades["fits"]["reference"]["kl"] != previous["fits"]["10"]["kl"]:
                    raise ValueError("Inconsistent ordinary 10M control")
        games, samples[trial] = matches(work, dest, pair, models, openings, stop)
        result = dict(seed=a.seed, positions=a.row["positions"], games=games, costs=prices, **grades)
        save(dest / "scores.json", result)
        cases[trial] = result
    stop()
    report = dict(role="development", primary="replication", study=digest(root / "study.json"),
                  code=digest(Path(__file__)), source=study.SCREEN, openings=sha, families=len(set(families)),
                  starts=len(families), cap=dev.CAP, bootstrap_seed=arena.SEED, draws=arena.DRAWS, trials=cases)
    if "replication" in samples:
        report["pooled_2m"] = pooled(samples["original"], samples["replication"], families)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--through", choices=TRIALS, default=TRIALS[-1])
    args = parser.parse_args()
    work = args.work.resolve()
    output = run(work, args.through)
    dest = work / f"v64/attention/{args.through}.json"
    save(dest, output)
    print(dest, digest(dest), flush=True)
