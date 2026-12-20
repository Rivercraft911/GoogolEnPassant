"""Freeze rolling Book forecasts and score earlier predictions on later finished budgets."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import v64_endpoints as dev
from benchmarks.evaluation.rev2_league import opening_book
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import v64_early as early, v64_laws as laws, v64_recovery as recovery
from benchmarks.reporting.v64_endpoints import RESULTS, RIVALS
from benchmarks.training.rev2_study import opening_scores


SEED = recovery.SEED
BOARD_SEED, FAMILY_SEED, DRAWS = 641150, 641151, 4096
GRID = np.arange(10, 2001) / 1000


def profile(marks, means):
    """Profile both constrained least squares fits. Rows are whole learning curves."""
    d = np.asarray(marks, float)
    y = np.asarray(means, float)
    if (d.ndim != 1 or len(d) < 3 or not np.isfinite(d).all() or d[0] <= 0 or (np.diff(d) <= 0).any()
            or y.ndim != 2 or not len(y) or y.shape[1] != len(d)
            or not np.isfinite(y).all() or (y <= 0).any()):
        raise ValueError("Expected positive, aligned observations in increasing budget order")
    x = (d / 10) ** -GRID[:, None]
    xm = x.mean(axis=1)
    xc = x - xm[:, None]
    xx = (x*x).sum(axis=1)
    var = (xc*xc).sum(axis=1)
    output = {name: np.empty((len(y), 3)) for name in ("zero", "free")}
    for i in range(0, len(y), 64):
        block = y[i:i+64]
        mean = block.mean(axis=1, keepdims=True)
        # The nonnegative zero-floor slope is automatic for positive x and y.
        xy = np.einsum("ij,kj->ik", block, x)
        a = xy / xx
        gain = a * xy
        idx = np.arange(len(block))
        j = gain.argmax(axis=1)
        output["zero"][i:i+len(block)] = np.column_stack((np.zeros(len(j)), a[idx, j], GRID[j]))
        # If the unconstrained intercept is negative, the optimum is on the zero-floor face.
        cov = np.einsum("ij,kj->ik", block-mean, xc)
        slope = np.maximum(cov / var, 0.)
        floor = mean - slope*xm
        interior = floor >= 0
        gain = np.where(interior, len(d)*mean**2 + slope*cov, gain)
        j = gain.argmax(axis=1)
        amplitude = np.where(interior[idx, j], slope[idx, j], a[idx, j])
        output["free"][i:i+len(block)] = np.column_stack((np.maximum(0., floor[idx, j]), amplitude, GRID[j]))
    return output


def evaluate(parameters, budgets):
    floor, amplitude, exponent = parameters.T[:, :, None]
    return floor + amplitude * (np.asarray(budgets)/10)**-exponent


def board_means(cases, draws=DRAWS):
    """Use paired row draws across checkpoints and put the original sample first."""
    values = np.stack(list(cases.values()), axis=1).astype(float)
    if (len(values) != early.BOARDS or values.ndim != 2 or not np.isfinite(values).all()
            or values.min() < -1e-5 or draws < 1):
        raise ValueError("Expected complete V59 comparisons")
    rng = np.random.default_rng(BOARD_SEED)
    out = [values.mean(axis=0, keepdims=True)]
    for i in range(0, draws, 32):
        ids = rng.integers(len(values), size=(min(draws-i, 32), len(values)))
        # Count occurrences so the bootstrap needs only a small working set.
        counts = np.stack([np.bincount(row, minlength=len(values)) for row in ids])
        out.append(np.einsum("ij,jk->ik", counts, values) / len(values))
    return np.concatenate(out)


def family_weights(families, draws=DRAWS):
    """One pair per history, preserving family sizes and both colors."""
    index = {f: i for i, f in enumerate(dict.fromkeys(families))}
    if not index or draws < 1:
        raise ValueError("Missing families or draws")
    rng = np.random.default_rng(FAMILY_SEED)
    reps = rng.multinomial(len(index), np.full(len(index), 1/len(index)), size=draws)
    return np.vstack((np.ones(len(families)), reps[:, [index[f] for f in families]]))


def project(x, future, logits):
    """Propagate both game bounds, including negative weights in extrapolations."""
    if (x.ndim != 2 or future.ndim != 2 or len(x) != len(future)
            or logits.shape != (*x.shape, 2) or (logits[..., 0] > logits[..., 1]).any()
            or any(not np.isfinite(v).all() for v in (x, future, logits))):
        raise ValueError("Invalid predictors or score bounds")
    mean = x.mean(axis=1, keepdims=True)
    center = x-mean
    denom = (center**2).sum(axis=1, keepdims=True)
    if (denom == 0).any():
        raise ValueError("Cannot regress on a constant predictor")
    coeff = 1/x.shape[1] + ((future-mean)/denom)[:, :, None] * center[:, None, :]
    estimate = (np.einsum("ijk,ikb->ijb", np.maximum(0., coeff), logits)
                + np.einsum("ijk,ikb->ijb", np.minimum(0., coeff), logits[:, :, ::-1]))
    return np.exp(-np.logaddexp(0., -estimate))


def game_forecasts(rows, weights, marks, targets, means, predictions):
    if (rows.shape != (weights.shape[1], len(marks), 2) or means.shape != (len(weights), len(marks))
            or not np.isfinite(rows).all() or (rows < 0).any() or (rows > 1).any()
            or (rows[..., 0] > rows[..., 1]).any() or (weights < 0).any() or (weights.sum(axis=1) <= 0).any()):
        raise ValueError("Missing or invalid game results")
    n = 2*weights.sum(axis=1)[:, None, None]
    totals = 2*np.einsum("ij,jkb->ikb", weights, rows)
    logits = np.log(totals+.5)-np.log(n-totals+.5)
    flat = (totals[:, -1:]/n).repeat(len(targets), axis=1)
    log_d = project(np.broadcast_to(np.log(marks), means.shape),
                    np.broadcast_to(np.log(targets), (len(weights), len(targets))), logits)
    series = dict(flat=flat, log_positions=log_d,
                  **{k: project(means, v, logits) for k, v in predictions.items()})
    return {k: {str(m): dict(bounds=v[0, j].tolist(), interval=[
                float(np.quantile(v[1:, j, side], q)) for side, q in enumerate((.025, .975))])
                for j, m in enumerate(targets)} for k, v in series.items()}


def estimate(marks, targets, cases, scores, families, draws=DRAWS):
    if (tuple(cases) != tuple(marks) or not targets or set(targets) & set(marks)
            or len(set(targets)) != len(targets) or min(targets) <= 0):
        raise ValueError("Mismatched budgets")
    means = board_means(cases, draws)
    fitted = profile(marks, means)
    predicted = {name: evaluate(values, targets) for name, values in fitted.items()}

    def interval(x):
        return dict(estimate=float(x[0]), interval=np.quantile(x[1:], [.025, .975]).tolist())

    curves = {"flat": dict(forecasts={str(m): interval(means[:, -1]) for m in targets})}
    for name, values in fitted.items():
        floor, amplitude, exponent = values.T
        residual = evaluate(values[:1], marks)[0]-means[0]
        curves[name] = dict(
            floor=interval(floor), amplitude=interval(amplitude), exponent=interval(exponent),
            rms=float(np.sqrt((residual**2).mean())),
            boundary_draws=dict(zero_floor=int((floor[1:] == 0).sum()),
                                zero_amplitude=int((amplitude[1:] == 0).sum()),
                                exponent_limit=int(np.isin(exponent[1:], GRID[[0, -1]]).sum())),
            forecasts={str(m): interval(predicted[name][:, j]) for j, m in enumerate(targets)})
    weights = family_weights(families, draws)
    games = {r: game_forecasts(rows, weights, marks, targets, means, predicted) for r, rows in scores.items()}
    return dict(policy=curves, matches=games, draws=draws, board_seed=BOARD_SEED, family_seed=FAMILY_SEED)


def errors(prior, observed):
    """Observed minus projected. Keep all unfinished games in both error bounds."""
    pending = [m for m in observed if m not in prior["observed"]]
    if not pending or not prior["observed"].items() <= observed.items():
        raise ValueError("Earlier measurements changed or no later data")
    out = {}
    for m in pending:
        now = observed[m]
        policies, rivals = {}, {}
        for k, data in prior["policy"].items():
            gap = now["kl"]-data["forecasts"][m]["estimate"]
            policies[k] = dict(signed=gap, absolute=abs(gap))
        for r, methods in prior["matches"].items():
            low, high = now["scores"][r]
            rivals[r] = {}
            for name, forecasts in methods.items():
                a, b = forecasts[m]["bounds"]
                if not (0 <= a <= b <= 1 and 0 <= low <= high <= 1):
                    raise ValueError("Invalid observed or forecast score")
                left, right = 100*(low-b), 100*(high-a)
                rivals[r][name] = dict(signed_pp=[left, right],
                                        absolute_pp=[max(0., left, -right), max(abs(left), abs(right))])
        out[m] = dict(policy=policies, matches=rivals)
    return out


def run(work, through):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    stop = partial(dev.guard, work)
    stop()
    root = work/"v64/scale-eval"
    summary = root/f"book-{SEED}-laws-{through}m.json"
    report = read(summary)
    if report != laws.run(work, SEED, through):
        raise ValueError("Scaling receipts changed")
    fits = recovery.cohort(work, through)
    marks = list(fits)
    targets = [m for m in early.FORECAST if m not in marks]
    cases = {}
    panel, values = dev.losses(work, root, fits, stop, by_board=cases)
    _, sha, families = opening_book(work, "final")
    if (panel != report["frozen"]["panel"] or sha != report["games"]["openings"]
            or len(families) != 96 or len(set(families)) != 50):
        raise ValueError("Changed panel or openings")
    measured = {**report["frozen"]["observed"], **report["fits"]}
    results = {**report["early_games"]["games"]["scores"], **report["games"]["scores"]}
    observations = {}
    rows = {r: [] for r in RIVALS}
    for m, fit in fits.items():
        stop()
        if not values[m].items() <= measured[str(m)].items():
            raise ValueError("Changed development loss")
        rival_scores = {}
        for r, columns in rows.items():
            path = root/"matches"/str(SEED)/f"{m}m-vs-{r}"
            game = results[str(m)][r]
            pooled = read(path/"pooled/summary.json")
            check(path/"summary.json", game["receipt"])
            if dev.summarize(pooled, fit, game["opponent"], families) != game:
                raise ValueError("Game records differ")
            columns.append(opening_scores([path], pooled)[0])
            rival_scores[r] = game["observed_score_bounds"]
        observations[str(m)] = dict(weights=fit.identity()["weights"], kl=values[m]["kl"], scores=rival_scores)
    score_rows = {r: np.stack(cols, axis=1) for r, cols in rows.items()}
    earlier = {}
    for m in laws.BUDGETS[:laws.BUDGETS.index(through)]:
        path = root/f"book-{SEED}-refit-{m}m.json"
        prior = read(check(path, digest(RESULTS/f"v64-refit-{m}m.json")))
        earlier[str(m)] = dict(sha256=digest(path), errors=errors(prior, observations))
    stop()
    return dict(role="development", seed=SEED, millions=through, params=report["params"],
                script=digest(Path(__file__)), inputs=digest(summary), earlier=earlier,
                observed=observations, **estimate(marks, targets, cases, score_rows, families))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--through", type=int, required=True, choices=laws.BUDGETS)
    args = parser.parse_args()
    work = args.work.resolve()
    result = run(work, args.through)
    path = work/"v64/scale-eval"/f"book-{SEED}-refit-{args.through}m.json"
    save(path, result)
    print(path, digest(path))


if __name__ == "__main__":
    main()
