"""Lock policy-error projections from 2M, 4M and 8M before scoring the longer fits."""

import argparse
from functools import partial
import math
from pathlib import Path

import numpy as np

from benchmarks.evaluation import v64_endpoints as dev
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting.v64_endpoints import baseline
from benchmarks.training.v64_forks import directories
from benchmarks.training.v64_cooldown import project


EARLY = (2, 4, 8)
FORECAST = (10, 20, 30, 40, 60, 180)
BOARDS = 8192
DRAWS = 4096
BOOT = 641133


def curves(values):
    """Fit in log space at zero floor. Solve the free floor analytically for equal doublings."""
    if len(values) != 3 or not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("Expected three positive KL observations")
    a, b, c = (float(x) for x in values)
    if not a > b > c:
        return dict(zero=None, free=None)
    def curve(floor, center, exponent):
        return dict(floor=floor, exponent=exponent,
                    forecast={str(m): floor+(center-floor)*(m/4)**-exponent for m in FORECAST})
    out = dict(zero=curve(0., math.exp(sum(map(math.log, (a, b, c)))/3),
                          math.log2(a/c)/2), free=None)
    ratio = (b-c)/(a-b)
    if 0 < ratio < 1:
        floor = c - (b-c)*ratio/(1-ratio)
        if -1e-14 <= floor < c:
            out["free"] = curve(max(floor, 0.), b, -math.log2(ratio))
    return out


def frozen(laws):
    """Evaluate the already published V63 assumptions also at the new intermediate points."""
    base = laws["observed"]["book"]["10"]["kl"]
    predictions = {}
    for row in laws["scenarios"]["book"]:
        value = row["floor"]
        forecasts = {str(m): value+(base-value)*(m/10)**-row["alpha"]
                     for m in (*EARLY, *FORECAST)}
        for m in (30, 60, 180):
            if abs(forecasts[str(m)] - row["estimates"][str(m)]["kl"]) > 1e-12:
                raise ValueError("V63 reproduction failed")
        predictions[f"v63_{row['fraction']:g}"] = forecasts
    return predictions


def bootstrap(by_board, draws=DRAWS):
    """Resample the same V59 rows for all three fits. Only panel uncertainty is represented."""
    if set(by_board) != set(EARLY) or draws < 1:
        raise ValueError("Need 2M, 4M and 8M observations")
    data = np.stack([by_board[k] for k in EARLY]).astype(np.float64)
    if data.shape != (3, BOARDS) or not np.isfinite(data).all() or data.min() < -1e-5:
        raise ValueError("Incomplete development measurements")
    rng = np.random.default_rng(BOOT)
    rows = []
    for i in range(0, draws, 32):
        ids = rng.integers(BOARDS, size=(min(draws-i, 32), BOARDS))
        rows.extend(curves(values) for values in data[:, ids].mean(axis=-1).T)
    def bounds(series):
        return np.quantile(series, [.025, .975]).tolist()
    result = {}
    for family in ("zero", "free"):
        valid = [r[family] for r in rows if r[family] is not None]
        stat = dict(valid=len(valid), invalid=draws-len(valid))
        if len(valid) >= 100:
            stat["conditional_interval"] = dict(
                floor=bounds([r["floor"] for r in valid]),
                exponent=bounds([r["exponent"] for r in valid]),
                forecast={str(m): bounds([r["forecast"][str(m)] for r in valid]) for m in FORECAST})
        result[family] = stat
    return dict(draws=draws, seed=BOOT, **result)


def endpoint(work, seed, m, donor):
    """Check that a finished cooldown originates in this exact main training path."""
    from benchmarks.training import rev2, rev2_prefix
    folder, root = directories(work, seed, m)
    dest = root/"cooldown"
    done = read(root/"finished.json")
    fork = read(rev2.checked(root/"fork.json", done["fork"]))
    data = read(rev2.checked(root/"donor.json", fork["state"]))
    model = dest/"model.json"
    row = read(rev2.checked(model, done["model"]))
    doc = data["progress"]
    boundary = project(doc, m*1_000_000)
    prefix = boundary["curve"]
    if (donor.weights.parent.resolve() != folder.resolve() or donor.seed != seed
            or donor.sources["metadata"] != fork["donor_model"]
            or data["request"] != digest(folder/"request.json") or fork["role"] != "development"
            or data["millions"] != m or data["donor"] != donor.millions or fork["budget"] != m
            or doc["curve"] != donor.row["curve"][:len(prefix)]
            or any(donor.row.get(k) != v for k, v in doc["spec"].items())
            or any(row.get(k) != v for k, v in boundary["spec"].items())
            or row["seed"] != seed or done["new_visits"] != m*250_000 or row["steps"] != 1954*m
            or len(row["curve"]) != 2*m or row["curve"][-1]["step"] != row["steps"]):
        raise ValueError("Inconsistent diagnostic provenance")
    rev2_prefix.validate(dest, row, row["curve"], prefix)
    weights = rev2.checked(dest/"model.safetensors", row["weights_sha256"])
    return dev.Fit(weights, row, dict(metadata=digest(model), completion=digest(root/"finished.json"),
                                      donor=fork["donor_model"]))


def run(work, seed):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    stop = partial(dev.guard, work)
    stop()
    folder, _ = directories(work, seed, 2)
    donor = dev.finished(work, folder)
    fits = {m: endpoint(work, seed, m, donor) for m in EARLY}
    root = work/"v64/scale-eval"
    root.mkdir(exist_ok=True)
    cases = {}
    info, observed = dev.losses(work, root, fits, stop, by_board=cases)
    stop()
    return dict(role="development", seed=seed, panel=info,
                observed={str(m): dict(**fits[m].identity(), **observed[m]) for m in EARLY},
                early=curves([observed[m]["kl"] for m in EARLY]),
                panel_uncertainty=bootstrap(cases), previous=frozen(baseline()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--seed", type=int, default=6411)
    args = p.parse_args()
    work = args.work.resolve()
    report = run(work, args.seed)
    out = work/"v64/scale-eval"/f"book-{args.seed}-early.json"
    save(out, report)
    print(out.name, digest(out), report["early"])


if __name__ == "__main__":
    main()
