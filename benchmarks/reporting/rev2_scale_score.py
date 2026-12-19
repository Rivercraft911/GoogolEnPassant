"""Score the two 30M Book schedules, stratified by opening suite and paired by family."""

import numpy as np

from benchmarks.data.rev2_scale_openings import SUITE_NAMES
from benchmarks.evaluation.rev2_matches import DRAWS
from benchmarks.reporting.rev2_comparison import paired
from benchmarks.reporting.rev2_gate import PANELS


SEED = 710220
ARMS = ("fresh", "replay")


def draw(bounds, labels, rng, n):
    """Each row already averages both colors. Keep all seeds in a sampled family together."""
    index = {name: i for i, name in enumerate(dict.fromkeys(labels))}
    ids = np.array([index[label] for label in labels])
    counts = np.bincount(ids)
    sums = np.zeros((len(index), 2))
    np.add.at(sums, ids, bounds.mean(0))
    samples = np.empty((n, 2))
    for start in range(0, n, 256):
        rows = samples[start:start+256]
        choice = rng.integers(len(index), size=(len(rows), len(index)))
        rows[:] = sums[choice].sum(axis=1) / counts[choice].sum(axis=1, keepdims=True)
    return samples


def summarize(values, families, *, draws=DRAWS, contrast=False):
    """Keep suite shares fixed. Sample families independently inside each suite."""
    if set(values) != set(families) or set(values) != set(SUITE_NAMES) or draws < 1:
        raise ValueError("Expected all three suites")
    rng = np.random.default_rng(SEED)
    used, by_suite, means, samples = set(), {}, [], []

    def estimate(rows, sims):
        return dict(bounds=rows.mean(0).tolist(), by_seed=rows.tolist(),
                    ci95=[float(np.quantile(sims[:, i], q)) for i, q in enumerate((.025, .975))])

    for name in SUITE_NAMES:
        keys = families[name]
        b = np.asarray(values[name], dtype=float)
        if (not len(keys) or b.ndim != 3 or b.shape[1:] != (len(keys), 2) or not len(b)
                or (means and len(b) != len(means[0])) or used.intersection(keys)
                or not np.isfinite(b).all() or (b[..., 0] > b[..., 1]).any()
                or b.min() < (-1 if contrast else 0) or b.max() > 1):
            raise ValueError(f"Invalid bounds, seeds or overlapping families in {name}")
        used.update(keys)
        samples.append(draw(b, keys, rng, draws))
        means.append(b.mean(1))
        by_suite[name] = dict(**estimate(means[-1], samples[-1]), starts=len(keys), families=len(set(keys)))
    return dict(**estimate(np.mean(means, axis=0), np.mean(samples, axis=0)), suites=by_suite,
                draws=draws, bootstrap_seed=SEED, families=len(used))


def comparison(a, b, families):
    """A paired change against a common opponent includes the worst and best unfinished scores."""
    if (set(a) != set(b) or any(np.shape(a[k]) != np.shape(b[k]) for k in a)):
        raise ValueError("Different opponent panels")
    return summarize({k: np.asarray(v) - np.asarray(b[k])[..., ::-1] for k, v in a.items()},
                     families, contrast=True)


def panels(results, candidate, reference):
    """Use the same tolerances as the 10M confirmation on the previously examined cases."""
    a, b = results[candidate], results[reference]
    if len(a) != len(b) or not a:
        raise ValueError("Expected pairs of evaluated models")
    output = {}
    for key, (count, margin) in PANELS.items():
        cases = sorted(a[0][key])
        if len(cases) != count or any(sorted(r[key]) != cases for r in a+b):
            raise ValueError(f"Different {key} IDs")

        def flags(group):
            return [[r[key][c] for c in cases] for r in group]

        result = paired(flags(a), flags(b))
        output[key] = dict(**result, margin=margin, within_margin=result["change"] >= -margin,
                           lower_clears_margin=result["ci95"][0] >= -margin)
    return output


def evidence(direct, checks):
    """The first seed is exploratory. A second seed repeats the training, using the same openings."""
    result = {}
    for arm in ARMS:
        def lower(bounds):
            return bounds[0] if arm == "fresh" else 1 - bounds[1]
        point = lower(direct["bounds"])
        lower95 = lower(direct["ci95"])
        rows = [lower(v) for v in direct["by_seed"]]
        tests = checks[arm]
        if (not 1 <= len(rows) <= 2 or set(tests) != set(PANELS)
                or any(len(r["by_seed"]) != len(rows) for r in tests.values())):
            raise ValueError("Mismatched training seeds or missing panels")
        # A sum of three rounded suite means can put an exact tie one ulp above half.
        positive = point >= .55 - 1e-12 and min(lower95, *rows) > .5 + 1e-12
        safe = all(r["within_margin"] for r in tests.values())
        uncertain = [k for k, r in tests.items() if not r["lower_clears_margin"]]
        result[arm] = dict(score_floor=point, lower95=lower95, by_seed=rows,
                           match=positive, within_margins=safe, margins_unresolved=uncertain,
                           replicated=len(rows) == 2 and positive and safe and not uncertain)
    return result
