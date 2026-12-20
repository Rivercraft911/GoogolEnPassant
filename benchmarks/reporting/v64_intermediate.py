"""Check the frozen Book forecasts at 20M or 40M without using either to refit them."""

import argparse
from functools import partial
from pathlib import Path

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_dev_checks as panels, v64_endpoints as dev
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import (v64_early as early, v64_endpoints as endpoints, v64_laws as laws,
                                  v64_panels, v64_refit as forecasts)
from benchmarks.training.v64_forks import DONORS, directories


SEED = forecasts.SEED
BUDGETS = (20, 40)


def compare(mark, observed, first, refits):
    """Return errors from every forecast issued before this diagnostic was measured."""
    if mark not in BUDGETS or set(refits) != set(laws.BUDGETS):
        raise ValueError("Require three frozen refits and a separate intermediate budget")
    m = str(mark)
    predictions = {**first["previous"], **{k: v["forecast"] for k, v in first["early"].items() if v}}
    earlier = laws.forecast_errors({mark: observed["kl"]}, predictions)
    errors = {}
    history = {}
    for through in laws.BUDGETS:
        report = refits[through]
        past = report["observed"]
        if (report["seed"] != SEED or report["millions"] != through or report["params"] != 982_214
                or set(past) != {str(x) for x in (*early.EARLY, *laws.BUDGETS) if x <= through}
                or not history.items() <= past.items() or any(v["weights"] == observed["weights"]
                                                             for v in past.values())):
            raise ValueError("Incompatible reference players or forecasts")
        history = past
        result = forecasts.errors(report, {**past, m: observed})[m]
        kind = "interpolation" if through > mark else "extrapolation"
        errors[str(through)] = dict(kind=kind, **result)
    return dict(early=earlier, refits=errors)


def run(work, mark):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    if mark not in BUDGETS:
        raise ValueError("Expected 20M or 40M")
    stop = partial(dev.guard, work)
    stop()
    root = work/"v64/scale-eval"
    sources = {}

    def frozen(key):
        stamp = digest(endpoints.RESULTS/f"v64-{key}.json")
        sources[key] = stamp
        return read(check(root/f"book-{SEED}-{key}.json", stamp))

    first = frozen("early")
    refits = {n: frozen(f"refit-{n}m") for n in laws.BUDGETS}
    folder, branch = directories(work, SEED, mark)
    donor = dev.finished(work, folder)
    if donor.identity()["weights"] != refits[60]["observed"][str(DONORS[mark])]["weights"]:
        raise ValueError("Different training trajectory")
    player = early.endpoint(work, SEED, mark, donor)
    if (player.row["params"] != 982_214 or player.row["passes"] != 2 or player.millions != mark
            or player.row["shards"] != donor.row["shards"][:mark*2]):
        raise ValueError("Expected the matching diagnostic weights and training blocks")
    panel, measurements = dev.losses(work, root, {mark: player}, stop)
    if panel != first["panel"]:
        raise ValueError("Changed KL panel")
    stop()
    protocol = v64_panels.cpu_protocol()
    checks = panels.panels(work)
    raw, cases = panels.score(player.weights.parent, player.row, checks, root/"panels", protocol)
    games = endpoints.games(work, root, {mark: player}, endpoints.baseline(), stop)
    if games["attempted"] != 384 or games["families"] != 50 or games["direct"]:
        raise ValueError("Expected only the two fixed rivals on the original starts")
    obs = dict(weights=player.identity()["weights"], kl=measurements[mark]["kl"],
               scores={k: v["observed_score_bounds"] for k, v in games["scores"][str(mark)].items()})
    errors = compare(mark, obs, first, refits)
    stop()
    done = read(branch/"finished.json")
    return dict(role="development", seed=SEED, millions=mark, params=player.row["params"],
                sources=sources, fit=player.identity(), new_visits=done["new_visits"], train_s=done["train_s"],
                panel=panel, policy=measurements[mark], games=games, errors=errors, protocol=protocol,
                stats=v64_panels.summarize(cases), checks={k: raw[k]["sha256"] for k in checks})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--budget", type=int, choices=BUDGETS, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    result = run(work, args.budget)
    path = work/f"v64/scale-eval/book-{SEED}-intermediate-{args.budget}m.json"
    save(path, result)
    print(path, digest(path))


if __name__ == "__main__":
    main()
