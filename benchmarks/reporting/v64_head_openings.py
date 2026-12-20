"""Check head count and extra data on three separate development opening suites."""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_matches as arena, v64_endpoints as dev
from benchmarks.evaluation.rev2_league import RIVALS
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import v64_attention as heads, v64_geometry as geo, v64_openings as openings
from benchmarks.reporting.rev2_endpoint_games import paired_change
from benchmarks.reporting.v64_endpoints import RESULTS
from benchmarks.training import v64_budget as fit

PAIRS = (("twelve", "six"), ("twelve", "fresh"), ("fresh", "six"))
OPPONENTS = ("l1", "pawn")
NEW = PAIRS + tuple((a, k) for a in ("twelve", "fresh") for k in OPPONENTS)
SEED = openings.SEED


def players(work, root, original, budget):
    six, donor, recipe, _ = fit.inputs(work)
    fresh = fit.player(root/"fresh", six, donor, recipe)
    twelve, model = heads.checked(work/"v64/attention", "long", six.row["shards"])
    heads.check_pair(six.row, twelve.row, "longer")
    if (six.identity() != original["fits"]["10"] or budget["seed"] != SEED
            or budget["source"] != digest(RESULTS/"v64-attention.json")
            or not twelve.identity().items() <= budget["fits"]["twelve"].items()
            or not fresh.identity().items() <= budget["fits"]["fresh"].items()):
        raise ValueError("Different attention or time comparison")
    return dict(six=six, fresh=fresh, twelve=twelve), model


def summarize(label, families, scores, arrays):
    expected = {a+"-"+b for a, b in PAIRS}
    expected.update(a+"-"+b for a in ("six", "twelve", "fresh") for b in OPPONENTS)
    if (len(families) != 128 or len(set(families)) != openings.FAMILIES[label]
            or set(scores) != expected or set(arrays) != expected):
        raise ValueError("Incomplete opening suite or pairings")
    for key, row in scores.items():
        x = arrays[key]
        if (row["attempted"] != 256 or row["completed"]+row["incomplete"] != 256
                or row["grouped"]["families"] != len(set(families)) or x.shape != (1, 128, 2)
                or not np.isfinite(x).all() or (x < 0).any() or (x > 1).any() or (x[..., 1] < x[..., 0]).any()
                or x.mean((0, 1)).tolist() != row["observed_score_bounds"]):
            raise ValueError("Wrong score count, families or bounds")
    changes = {a+"-"+b: {k: paired_change(arrays[a+"-"+k], arrays[b+"-"+k], families)
                         for k in OPPONENTS} for a, b in PAIRS}
    return dict(starts=len(families), families=len(set(families)), scores=scores, changes=changes,
                attempted=256*len(scores), incomplete=sum(r["incomplete"] for r in scores.values()))


def run(work):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    base = work/"v64"
    root = base/"budget"/str(SEED)
    out = root/"suites"

    def stop():
        geo.guard(work, out)

    stop()
    first = base/"opening-eval"
    sources = dict(openings=digest(RESULTS/"v64-openings-60m.json"), budget=digest(RESULTS/"v64-budget.json"))
    original = read(check(first/f"book-{SEED}-openings-60m.json", sources["openings"]))
    budget = read(check(root/"results.json", sources["budget"]))
    fits, model = players(work, root, original, budget)
    _, _, excluded, initial = openings.v64_extra.cohort(work, 60)
    books = openings.panels(work, excluded, initial)
    agents = {k: arena.load(check(work/RIVALS[k][0], RIVALS[k][1])) for k in OPPONENTS}
    agents.update({k: arena.load(fits[k].weights) for k in ("six", "fresh")})
    agents["twelve"] = geo.agent(fits["twelve"], model, stop)
    suites = {}
    for label, (path, sha, families) in books.items():
        previous = original["suites"][label]
        if previous["openings"] != sha:
            raise ValueError("Changed starting positions")
        scores, arrays = {}, {}
        for k in OPPONENTS:
            stop()
            key = "six-"+k
            dest = first/label/"matches"/str(SEED)/f"10m-vs-{k}"
            scores[key], arrays[key] = dev.verify(dest, check(path, sha), dest/"pooled", fits["six"],
                                                  RIVALS[k][1], families, stop)
            if scores[key] != previous["scores"]["10"][k]:
                raise ValueError("Reused game score differs")
        for a, b in NEW:
            stop()
            key = a+"-"+b
            expected = fits[a], (fits[b] if b in fits else RIVALS[b][1])
            scores[key], arrays[key] = geo.match(out/label/key, agents[a], agents[b], path, sha,
                                                 families, stop, expected)
            print(label, key, scores[key]["observed_score_bounds"], flush=True)
        suites[label] = dict(openings=sha, **summarize(label, families, scores, arrays))
    stop()
    return dict(role="development", primary=["realistic", "twelve-six"], seed=SEED, sources=sources,
                code=digest(Path(__file__)), fits={k: f.identity() for k, f in fits.items()}, cap=dev.CAP,
                group_plies=4, draws=arena.DRAWS, bootstrap_seed=arena.SEED, suites=suites)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    work = parser.parse_args().work.resolve()
    dest = work/f"v64/budget/{SEED}/openings.json"
    result = run(work)
    save(dest, result)
    print(dest, digest(dest))
