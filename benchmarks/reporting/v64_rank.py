"""Test whether inexpensive summaries of the labels can forecast later progress."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from benchmarks.data import v64_priority as source
from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_dev_checks import stamp
from benchmarks.evaluation.rev2_matches import L1, digest, read, save
from benchmarks.reporting import v64_priority as priority


RIDGE = .01


def entropy(p):
    return -(p*np.log(np.where(p > 0, p, 1.))).sum(1)


def features(rows, use_teacher):
    """Return a small order-invariant vector. All inputs are available in a training shard."""
    x, n, scores = rows["x"], rows["count"], rows["score"].astype(float)
    scored = scores != -1
    if (x.shape != (len(n), 64) or scores.shape != (len(n), 80) or not np.isfinite(scores).all()
            or np.any(n < 2) or np.any(n > 80) or not scored.any(1).all()
            or np.any(scored & (np.arange(80) >= n[:, None]))
            or np.any((scores[scored] < 0) | (scores[scored] > 1))):
        raise ValueError("Invalid archive input")
    best = scores.max(1)
    target = np.where(scored, np.exp((scores-best[:, None])/.02), 0.)
    target /= target.sum(1, keepdims=True)
    top = np.sort(scores, axis=1)[:, -5:]
    values = [np.count_nonzero(x, axis=1), n, scored.sum(1), entropy(target), *top.T]
    if use_teacher:
        p = rows["teacher"].astype(float)
        if (p.shape != scores.shape or not np.isfinite(p).all() or np.any(p < 0)
                or not np.allclose(p.sum(1), 1., atol=2e-6, rtol=0)
                or np.any(p[np.arange(80) >= n[:, None]])):
            raise ValueError("Invalid teacher probabilities")
        values.extend([entropy(p), *np.sort(p, axis=1)[:, -5:].T, (p*scored).sum(1),
                       (p*(scores == best[:, None])).sum(1), (target*p).sum(1),
                       -(target*np.log(np.maximum(p, 1.e-12))).sum(1)])
    return np.stack(values, axis=1).astype(float)


def design(x):
    """Include each pairwise interaction and square exactly once."""
    i, j = np.triu_indices(x.shape[1])
    return np.column_stack([x, x[:, i]*x[:, j]])


def learn(x, target):
    data = design(x)
    if target.shape != (len(x),) or not np.isfinite(target).all() or len(x) == 0:
        raise ValueError("Invalid target")
    mu = data.mean(0)
    sigma = data.std(0)
    scale = np.divide(1., sigma, out=np.zeros_like(sigma), where=sigma > 1.e-10)
    z = (data-mu)*scale
    gram = np.einsum("bi,bj->ij", z, z, optimize=False)
    gram.flat[::len(gram)+1] += RIDGE*len(z)
    b = np.einsum("bi,b->i", z, target-target.mean(), optimize=False)
    w = np.linalg.solve(gram, b)*scale
    intercept = target.mean() - np.sum(w*mu)
    if not np.isfinite(w).all() or not np.isfinite(intercept):
        raise ValueError("Nonfinite ranker")
    return dict(coefficients=w.tolist(), intercept=float(intercept), penalty=RIDGE)


def estimate(x, model):
    w = np.asarray(model["coefficients"])
    y = np.einsum("ij,j->i", design(x), w, optimize=False)+model["intercept"]
    if not np.isfinite(y).all():
        raise ValueError("Invalid estimates")
    return y


def samples(work):
    root = work/"v64/priority"
    a, b = root/"sample.json", root/"evaluation.json"
    study, dev = read(a), read(b)
    code = digest(Path(source.__file__))
    if (study["code"] != code or dev["code"] != code or study["source"] != source.SOURCE
            or study["rows"] != source.SIZE or study["prior"] != source.cases.ORIGINAL
            or study["shard"] != source.SHARD or study["seed"] != source.SEED
            or study["weights"] != {str(m): digest(source.prior(work, m)) for m in (1, 5)}
            or dev["teacher"] != L1 or dev["panel"] != priority.SOURCES[priority.DEV]
            or dev["device"] != "cpu" or dev["batch"] != 64):
        raise ValueError("Unverified training or evaluation inputs")
    train = source.cases.load(a.with_suffix(".npz"))
    path, sha = source.cases.source(work, source.SHARD)
    ids = train["selected"]
    if (sha != source.SOURCE or ids.shape != (source.SIZE,) or np.any(ids < 0)
            or len(np.unique(ids)) != len(ids)):
        raise ValueError("Invalid sample")
    with np.load(check(path, source.SOURCE), allow_pickle=False) as f:
        for key in (*source.FIELDS, "teacher"):
            np.testing.assert_array_equal(f[key][ids], train[key], strict=True)
    with np.load(check(work/priority.DEV, dev["panel"]), allow_pickle=False) as f:
        test = {k: f[k] for k in source.FIELDS}
    test["teacher"] = source.cases.load(b.with_suffix(".npz"))["teacher"]
    a_keys, b_keys = [source.cases.families(d["x"], d["aux"]) for d in (train, test)]
    if (np.intersect1d(a_keys, b_keys).size or len(np.unique(a_keys)) != source.SIZE
            or source.cases.exposed(source.cases.index(work), a_keys).any()):
        raise ValueError("Placement overlap")
    return train, test, dict(train=digest(a), test=digest(b), setup_s=study["prepare_s"],
                             inference_s=study["inference_s"], teacher_s=dev["seconds"])


def evaluate(panel, work, ranked):
    results, diffs, fields = {}, [], []
    for size in ("book", "blunder", "blunder_other"):
        name = size.split("_")[0]
        seeds, losses, hits = priority.measurements(work, name, panel)
        ids = [i for i, seed in enumerate(seeds) if size != "blunder_other" or seed != 6211]
        masks = {k: np.broadcast_to(p, (len(ids), len(p))) for k, p in ranked.items()}
        results[size], delta = priority.compare(masks, (losses[5]-losses[10])[ids],
                                               (hits[10]-hits[5])[ids])
        diffs.extend(delta)
        fields.extend(channel for rule in results[size].values() for channel in rule.values())
    for field, bounds in zip(fields, priority.intervals(diffs), strict=True):
        field["excess_ci95"] = bounds
    def good(row):
        return ((row["loss"]["share"] or 0) >= .65 and row["loss"]["excess_ci95"][0] > 0
                and row["hits"]["excess"] >= 0)
    eligible = [k for k in ranked if all(good(results[name][k]) for name in priority.SIZES)]
    return results, eligible


def run(work):
    source.guard(work)
    train, test, inputs = samples(work)
    target = train["loss1"]-train["loss5"]
    groups, _, _ = priority.signals(work)
    models, ranked = {}, {}
    for key in ("archive", "mixed"):
        start = monotonic()
        use_teacher = key == "mixed"
        model = learn(features(train, use_teacher), target)
        seconds = monotonic()-start
        source.guard(work)
        begin = monotonic()
        pred = estimate(features(test, use_teacher), model)
        ranked[key] = priority.half(pred, groups)
        elapsed = monotonic()-begin
        models[key] = dict(model=model, fit_s=seconds, rank_s=elapsed,
                           sample_mean=float(target.mean()), prediction_mean=float(pred.mean()))
    source.guard(work)
    panel = read(check(priority.ROOT/"v63-size-panels.json", priority.PANELS))
    results, eligible = evaluate(panel, work, ranked)
    source.guard(work)
    return dict(role="development", code=digest(Path(__file__)), measurements=priority.PANELS,
                source=source.SOURCE, panel=priority.SOURCES[priority.DEV], inputs=inputs,
                train_size=source.SIZE, test_size=priority.BOARDS, params=priority.SIZES,
                models=models, results=results, eligible=eligible,
                bootstrap=dict(seed=priority.SEED, draws=priority.DRAWS))


def summary(result):
    """The public receipt contains costs and scores. The actual predictors remain on the SSD."""
    compact = {k: v for k, v in result.items() if k != "models"}
    compact["models"] = {}
    for key, row in result["models"].items():
        stats = {k: v for k, v in row.items() if k != "model"}
        model = row["model"]
        compact["models"][key] = dict(**stats, parameters=len(model["coefficients"])+1,
                                       model_sha256=stamp(model), penalty=model["penalty"])
    return compact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    result = run(work)
    out = work/"v64/priority/rank.json"
    save(out, result)
    save(out.with_name("rank-summary.json"), dict(**summary(result), report=digest(out)))
    print(out, digest(out), "eligible", result["eligible"])
    for name, scores in result["results"].items():
        for key, row in scores.items():
            print(name, key, row["loss"]["share"], row["loss"]["excess_ci95"], row["hits"]["excess"])


if __name__ == "__main__":
    main()
