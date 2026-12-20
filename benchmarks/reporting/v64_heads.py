"""Grade attention variants at fixed data against six and four heads."""

import argparse
from functools import partial
from pathlib import Path

import mlx.core as mx

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.evaluation.v64_endpoints import Fit
from benchmarks.reporting import v64_geometry as geo
from benchmarks.training import v64_heads as study


CONTROLS = geo.study.KEYS[:2]
EXTRA = (("128x8", "128x4"),)


def prior_matches(directory):
    names = [f"{k}-vs-{r}" for k in CONTROLS for r in ("pawn", "l1")] + ["128x4-vs-reference"]
    return {name: directory/"games"/name for name in names}


def completed(root, key, shards):
    folder = root/key
    spec = study.setup(key, shards)
    row = read(folder/"model.json")
    geo.study.verify(spec, row)
    progress = read(folder/"progress.json")
    if (read(folder/"request.json") != spec or progress["spec"] != spec or progress["curve"] != row["curve"]
            or any(r["passes"] != 2 for r in row["curve"])):
        raise ValueError("Changed attention configuration or training order")
    weights = check(folder/"model.safetensors", row["weights_sha256"])
    return Fit(weights, row, dict(metadata=digest(folder/"model.json"), progress=digest(folder/"progress.json")))


def verify(result, old, keys):
    games = result["games"]
    direct = {CONTROLS[1], *keys, "128x8-vs-128x4"}
    rivals = games["scores"]
    if (set(result["fits"]) != set(rivals) or set(rivals) != {*CONTROLS, *keys}
            or result["protocol"] != old["protocol"] or games["openings"] != old["games"]["openings"]
            or any(direct != set(x) for x in (result["comparisons"], games["direct"], games["changes"]))
            or games["attempted"] != 192*(5+3*len(keys)+1)):
        raise ValueError("Missing or inconsistent attention comparisons")
    for k in CONTROLS:
        if (result["fits"][k] != old["fits"][k] or result["costs"][k] != old["costs"][k]
                or rivals[k] != old["games"]["scores"][k]):
            raise ValueError("Original geometry result changed")
    if (games["direct"]["128x4"] != old["games"]["direct"]["128x4"]
            or games["changes"]["128x4"] != old["games"]["changes"]["128x4"]
            or result["comparisons"]["128x4"] != old["comparisons"]["128x4"]):
        raise ValueError("Prior comparison changed")
    return result


def run(work, extension=False):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    seed = geo.study.SEED
    root = work/"v64/heads"/str(seed)
    prior = work/"v64/geometry"/str(seed)
    stop = partial(geo.guard, work, root)
    stop()
    design, shards, old = study.protocol(work)
    if read(root/"study.json") != design:
        raise ValueError("Changed attention study")
    receipt = digest(root/"study.json")
    fits, _ = geo.players(work, prior, CONTROLS)
    models = {k: geo.study.load(f.weights) for k, f in fits.items()}
    keys = study.PRIMARY + ((study.OPTIONAL,) if extension else ())
    if extension and not study.eligible(read(root/"primary.json"), old, receipt,
                                        digest(root/study.PRIMARY[0]/"model.safetensors")):
        raise ValueError("Extension criterion failed")
    for k in keys:
        stop()
        fits[k] = completed(root, k, shards)
        models[k] = study.load(fits[k].weights)
    if len({f.row["weights_sha256"] for f in fits.values()}) != len(fits):
        raise ValueError("Reused weights")
    archive = read(check(work/"v63/scale-cache/manifest20.json", design["source"]["manifest"]))
    costs = geo.price(fits, archive["shards"])
    panels = geo.evaluate_models(work, root, fits, models, stop, extra=EXTRA)
    history = prior_matches(prior)
    games = geo.games(work, root, fits, models, stop, extra=EXTRA, prior=history)
    stop()
    result = dict(role="development", positions=2_000_000, seed=seed, primary=keys[0], anchor="reference",
                  study=receipt, parent=study.PREVIOUS, costs=costs, games=games, reused_games=192*len(history),
                  **panels)
    return verify(result, old, keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--extension", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    result = run(work, args.extension)
    filename = "extended.json" if args.extension else "primary.json"
    path = work/"v64/heads"/str(geo.study.SEED)/filename
    save(path, result)
    print(path, digest(path))


if __name__ == "__main__":
    main()
