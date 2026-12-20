"""Measure all training-pass schedules on the same 320 additional opening families."""
import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_matches as arena, v64_endpoints as dev
from benchmarks.evaluation.rev2_league import opening_book, RIVALS
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import v64_depth, v64_extra, v64_growth
from benchmarks.reporting.rev2_endpoint_games import paired_change
from benchmarks.reporting.v64_endpoints import RESULTS

SEED = 6411
ARMS = {"depth": ("full", "late"), "growth": ("matched", "extra")}
OPPONENTS = ("l1", "pawn")


def cohort(work, study, original):
    if study not in ARMS:
        raise ValueError("Unknown pass study")
    root = work/"v64"/study/str(SEED)
    if original["study"] != digest(root/"study.json") or original["seed"] != SEED:
        raise ValueError("Different pass schedule")
    if study == "depth":
        training = v64_depth.depth
        control, source, plan = training.inputs(work)
        if read(root/"study.json") != plan:
            raise ValueError("Different depth inputs")
        fits = dict(control=control)
        for arm in ARMS[study]:
            fits[arm] = v64_depth.player(root/arm, training.schedule(source, arm), control.row["curve"])
    else:
        fits, _ = v64_growth.players(work, root, SEED)
    if set(fits) != {"control", *ARMS[study]} or original["role"] != "development":
        raise ValueError("Inconsistent players or scope")
    for name, p in fits.items():
        identity = dict(**p.sources, positions=p.row["positions"], params=p.row["params"],
                        weights=p.row["weights_sha256"])
        if not identity.items() <= original["fits"][name].items():
            raise ValueError("Different fitted player")
    return fits


def contrasts(study):
    first, second = ARMS[study]
    pair = (first, second) if study == "depth" else (second, first)
    return ((first, "control"), (second, "control"), pair)


def summarize(study, scores, values, families):
    direct = contrasts(study)
    expected = set(direct) | {(a, b) for a in ("control", *ARMS[study]) for b in OPPONENTS}
    if (set(scores) != expected or set(values) != expected or len(families) != 320
            or len(set(families)) != 320):
        raise ValueError("Incomplete pass matchups or families")
    for key, row in scores.items():
        x = values[key]
        if (row["attempted"] != 640 or row["incomplete"]+row["completed"] != 640
                or x.shape != (1, 320, 2) or not np.isfinite(x).all() or (x < 0).any() or (x > 1).any()
                or (x[..., 0] > x[..., 1]).any() or x.mean((0, 1)).tolist() != row["observed_score_bounds"]):
            raise ValueError("Missing games or invalid score bounds")
    comparisons = {a+"-"+b: {r: paired_change(values[a, r], values[b, r], families) for r in OPPONENTS}
                   for a, b in direct}
    return dict(scores={a+"-"+b: row for (a, b), row in scores.items()}, changes=comparisons,
                families=len(families), starts=len(families), new_games=4480, reused_games=1280,
                incomplete=sum(row["incomplete"] for row in scores.values()))


def run(work, study):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    root = work/"v64/pass-games"/study
    old = work/"v64/extra-eval"

    def stop():
        dev.guard(work)
        if (root/"STOP").exists():
            raise SystemExit("Stop requested")

    stop()
    checks = dict(study=digest(RESULTS/f"v64-{study}.json"), extra=digest(RESULTS/"v64-extra-60m.json"))
    prior = read(check(work/f"v64/scale-eval/book-{SEED}-{study}.json", checks["study"]))
    fits = cohort(work, study, prior)
    main, _, excluded, initial = v64_extra.cohort(work, 60)
    previous = read(check(old/f"book-{SEED}-extra-60m.json", checks["extra"]))
    path, sha, families = opening_book(work, "extra")
    v64_extra.verify_book(arena.book(check(path, sha)), families, initial)
    if (main[10].identity() != fits["control"].identity() or sha != excluded["v63/extra/book.json"]
            or previous["games"]["openings"] != sha or prior["games"]["openings"] == sha):
        raise ValueError("Unmatched main control, exclusions or openings")
    scores, values = {}, {}
    for name, player in fits.items():
        for rival in OPPONENTS:
            stop()
            file, stamp = RIVALS[rival]
            if name == "control":
                dest = old/f"matches/{SEED}/10m-vs-{rival}"
            else:
                dest = root/f"{name}-vs-{rival}"
                dev.play(player.weights, check(work/file, stamp), path, dest, stop)
            row, data = dev.verify(dest, path, dest/"pooled", player, stamp, families, stop)
            if name == "control" and row != previous["games"]["scores"]["10"][rival]:
                raise ValueError("Control game scores differ")
            scores[name, rival], values[name, rival] = row, data
            print(name, rival, row["observed_score_bounds"], flush=True)
    for a, b in contrasts(study):
        stop()
        dest = root/f"{a}-vs-{b}"
        dev.play(fits[a].weights, fits[b].weights, path, dest, stop)
        scores[a, b], values[a, b] = dev.verify(dest, path, dest/"pooled", fits[a], fits[b], families, stop)
        print(a, b, scores[a, b]["observed_score_bounds"], flush=True)
    stop()
    return dict(role="development", seed=SEED, study=study, sources=checks, primary=ARMS[study][0]+"-control",
                fits={k: v.identity() for k, v in fits.items()}, openings=sha, cap=dev.CAP, group_plies=4,
                draws=arena.DRAWS, bootstrap_seed=arena.SEED, **summarize(study, scores, values, families))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--study", choices=list(ARMS), required=True)
    args = p.parse_args()
    base = args.work.resolve()
    result = run(base, args.study)
    out = base/f"v64/pass-games/{args.study}/summary.json"
    save(out, result)
    print(out, digest(out))
