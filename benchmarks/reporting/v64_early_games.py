"""Predict later match scores with the three inexpensive, fully decayed Book fits."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import v64_endpoints as dev
from benchmarks.evaluation.rev2_league import opening_book
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import v64_early as early, v64_endpoints as league
from benchmarks.training.rev2_study import opening_scores
from benchmarks.training.v64_scale import BUDGETS


DRAWS = 4096
SEED = 641134


def weights(x, future):
    """OLS predictions at the future budgets, expressed as weights on the three observations."""
    x = np.asarray(x, float)
    forecast = np.asarray(future, float)
    if (x.shape != (len(early.EARLY),) or forecast.shape != (len(BUDGETS),)
            or not np.isfinite(x).all() or not np.isfinite(forecast).all()):
        raise ValueError("Need one finite predictor per point")
    if np.ptp(x) == 0:
        return None
    center = x-x.mean()
    return np.full((len(BUDGETS), len(x)), 1/len(x)) + np.outer(forecast-x.mean(), center)/(center@center)


def projected(totals, n, coeff):
    """Predict bounds on match score, preserving sign reversals in an extrapolation."""
    if (totals.ndim != 3 or totals.shape[1:] != (3, 2) or n.shape != (len(totals),)
            or coeff.shape != (3, 3) or not np.isfinite(totals).all() or not np.isfinite(coeff).all()
            or not np.all(np.isfinite(n) & (n > 0)) or (totals < 0).any()
            or (totals > n[:, None, None]).any() or (totals[:, :, 1] < totals[:, :, 0]).any()):
        raise ValueError("Invalid per-opening scores or forecast")
    logits = np.log(2*totals+.5)-np.log(2*(n[:, None, None]-totals)+.5)
    estimates = np.maximum(coeff, 0)@logits + np.minimum(coeff, 0)@logits[:, :, ::-1]
    return np.exp(-np.logaddexp(0, -estimates))


def predict(rows, families, errors, curves):
    """Bootstrap the same whole families at every budget. Row units are opening pairs."""
    if (rows.shape != (len(families), len(early.EARLY), 2) or not families or not np.isfinite(rows).all()
            or (rows < 0).any() or (rows > 1).any() or (rows[:, :, 0] > rows[:, :, 1]).any()):
        raise ValueError("Unaligned or invalid results")
    indices = {family: i for i, family in enumerate(dict.fromkeys(families))}
    ids = np.array([indices[f] for f in families])
    sizes = np.bincount(ids)
    groups = np.zeros((len(sizes), 3, 2))
    np.add.at(groups, ids, rows)
    picks = np.random.default_rng(SEED).integers(len(sizes), size=(DRAWS, len(sizes)))
    totals = np.concatenate([rows.sum(axis=0, keepdims=True), groups[picks].sum(axis=1)], axis=0)
    n = np.concatenate([[len(rows)], sizes[picks].sum(axis=1)])
    flat = (totals[:, -1:, :]/n[:, None, None]).repeat(len(BUDGETS), axis=1)
    def summarize(values):
        return {str(m): dict(bounds=values[0, i].tolist(),
                             family_interval=[float(np.quantile(values[1:, i, j], q))
                                              for j, q in enumerate((.025, .975))])
                for i, m in enumerate(BUDGETS)}

    output = {"flat": summarize(flat)}
    opts = {"log_positions": weights(np.log2(early.EARLY), np.log2(BUDGETS))}
    for name, curve in curves.items():
        if curve is not None:
            opts[name] = weights(errors, [curve["forecast"][str(m)] for m in BUDGETS])
    for name, coeff in opts.items():
        if coeff is not None:
            output[name] = summarize(projected(totals, n, coeff))
    return output


def run(work, seed):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    stop = partial(dev.guard, work)
    stop()
    root = work/"v64/scale-eval"
    raw = root/f"book-{seed}-early.json"
    kl = read(raw)
    donor, _ = early.directories(work, seed, 2)
    base = dev.finished(work, donor)
    players = {m: early.endpoint(work, seed, m, base) for m in early.EARLY}
    errors = [kl["observed"][str(m)]["kl"] for m in players]
    if (kl["role"] != "development" or kl["seed"] != seed or kl["early"] != early.curves(errors)
            or kl["panel"]["panel"] != "v59" or kl["panel"]["boards"] != early.BOARDS
            or any(not f.identity().items() <= kl["observed"][str(m)].items() for m, f in players.items())):
        raise ValueError("Different analysis, player or loss")
    games = league.games(work, root, players, league.baseline(), stop)
    starts, sha, families = opening_book(work, "final")
    check(starts, sha)
    if (games["attempted"] != 1536 or games["openings"] != sha or len(families) != 96
            or len(set(families)) != 50):
        raise ValueError("Different match design")
    estimates = {}
    for rival in league.RIVALS:
        arrays = []
        for m in players:
            stop()
            dest = root/"matches"/str(seed)/f"{m}m-vs-{rival}"
            data = read(dest/"pooled/summary.json")
            if dev.summarize(data, players[m], games["scores"][str(m)][rival]["opponent"],
                             families) != games["scores"][str(m)][rival]:
                raise ValueError("Different game receipt")
            arrays.append(opening_scores([dest], data)[0])
        estimates[rival] = predict(np.stack(arrays, axis=1), families, errors, kl["early"])
    return dict(seed=seed, role="development", early=digest(raw), loss=errors, budgets=list(BUDGETS),
                rivals=list(league.RIVALS), draws=DRAWS, bootstrap_seed=SEED, games=games,
                forecasts=estimates, script=digest(Path(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=6411)
    args = parser.parse_args()
    work = args.work.resolve()
    report = run(work, args.seed)
    out = work/"v64/scale-eval"/f"book-{args.seed}-early-games.json"
    save(out, report)
    print(out.name, digest(out), report["games"]["completed"], "finished games", flush=True)


if __name__ == "__main__":
    main()
