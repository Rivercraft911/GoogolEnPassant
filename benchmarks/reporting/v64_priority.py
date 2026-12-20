"""Use peer trajectories to locate subsequent improvement without training on the panel."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_dev_checks import DEV, SOURCES, stamp
from benchmarks.evaluation.rev2_matches import digest, read, save


ROOT = Path(__file__).resolve().parents[1]/"results"
PANELS = "de61b49fee1d30e72ede13458e2d4a20113e32817e4acb11538fca41c9f072a9"
SIZES = dict(book=982214, blunder=469142)
BOARDS, SEED, DRAWS = 8192, 641145, 4096


def half(scores, groups):
    """Within each material bin, include the top half and split ties equally."""
    scores, groups = np.asarray(scores), np.asarray(groups)
    if scores.ndim != 1 or scores.shape != groups.shape or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite priority for each board")
    weights = np.zeros(len(scores))
    for g in np.unique(groups):
        mask = groups == g
        values = scores[mask]
        pivot = np.partition(values, len(values)//2)[len(values)//2]
        fraction = (.5*len(values)-np.sum(values > pivot))/np.sum(values == pivot)
        weights[mask] = (values > pivot) + fraction*(values == pivot)
    return weights


def signals(work):
    with np.load(check(work/DEV, SOURCES[DEV]), allow_pickle=False) as data:
        n = data["count"]
        scores = data["score"].astype(float)
        pieces = (data["x"] != 0).sum(1)
        if (n.shape != (BOARDS,) or len(np.unique(data["source_line"])) != BOARDS
                or scores.shape != (BOARDS, 80) or not np.isfinite(scores).all()):
            raise ValueError("Wrong decision panel")
    scored = scores != -1
    if (not scored.any(1).all() or np.any(scored & (np.arange(80) >= n[:, None]))
            or np.any((scores[scored] < 0) | (scores[scored] > 1))):
        raise ValueError("Invalid archive scores")
    p = np.where(scored, np.exp((scores-scores.max(1, keepdims=True))/.02), 0.)
    p /= p.sum(1, keepdims=True)
    entropy = -(p*np.log(np.where(scored, p, 1.))).sum(1)
    return np.digitize(pieces, [8, 16, 24]), entropy, dict(legal=n, scored=scored.sum(1))


def measurements(work, name, panel):
    seeds, losses, hits = [], {}, {}
    for m in (1, 5, 10):
        fits = panel["players"][name][str(m)]
        ids = [f["seed"] for f in fits]
        if len(ids) != 3 or len(set(ids)) != 3 or (seeds and ids != seeds):
            raise ValueError("Misaligned seeds")
        seeds = ids
        cases = []
        for f in fits:
            identity = {k: f[k] for k in ("metadata", "weights", "protocol")}
            obj = read(work/"v63/size/panels"/stamp(identity)/"ordinary.json")
            row = obj["record"]
            y = row["cases"]
            if (f["size"] != name or f["params"] != SIZES[name] or f["positions"] != m*1_000_000
                    or f["passes"] != 2 or f["blend"] != .8 or f["variant"] != "echo"
                    or f["ordinary"]["sha256"] != obj["sha256"] or stamp(row) != obj["sha256"]
                    or row["identity"] != identity or row["panel"] != "ordinary"
                    or len(y["hits"]) != BOARDS or len(y["loss"]) != BOARDS
                    or not np.isfinite(y["loss"]).all() or not np.isin(y["hits"], [0, 1]).all()
                    or sum(y["hits"]) != f["ordinary"]["hits"]
                    or abs(np.mean(y["loss"])-f["ordinary"]["ce"]) > 2e-6):
                raise ValueError("Changed or invalid seed measurements")
            cases.append(y)
        losses[m], hits[m] = [np.array([r[k] for r in cases], dtype=float) for k in ("loss", "hits")]
    return seeds, losses, hits


def priorities(losses, groups, entropy, cheap):
    if any(x.shape != (3, len(groups)) for x in (losses[1], losses[5])):
        raise ValueError("Expected three aligned peer trajectories")
    rows = {}
    for i in range(3):
        others = [s for s in range(3) if s != i]
        a, b = [losses[m][others].mean(0) for m in (1, 5)]
        for key, ranks in dict(progress=a-b, residual=b-entropy, **cheap, uniform=np.zeros_like(a)).items():
            rows.setdefault(key, []).append(half(ranks, groups))
    return {k: np.stack(w) for k, w in rows.items()}


def compare(weights, loss_gain, hit_gain):
    """Each weight matrix includes exactly half the boards of each seed in expectation."""
    rows, differences = {}, []
    for name, selected in weights.items():
        if (selected.shape != loss_gain.shape or selected.shape != hit_gain.shape
                or not np.allclose(selected.mean(1), .5) or not np.isfinite(selected).all()
                or np.any(selected < 0) or np.any(selected > 1)):
            raise ValueError("Invalid group weights")
        metrics = {}
        for key, gain in (("loss", loss_gain), ("hits", hit_gain)):
            delta = ((2*selected-1)*gain).mean(0)
            differences.append(delta)
            avg = float(gain.mean())
            actual = float((2*selected*gain).mean())
            metrics[key] = dict(all=avg, chosen=actual, excess=float(delta.mean()),
                                share=actual/(2*avg) if avg > 0 else None,
                                per_seed_excess=((2*selected-1)*gain).mean(1).tolist())
        rows[name] = metrics
    return rows, differences


def intervals(differences, draws=DRAWS):
    columns = np.asarray(differences, float).T
    if columns.ndim != 2 or not columns.size or not np.isfinite(columns).all() or draws < 1:
        raise ValueError("Invalid paired gains")
    n = len(columns)
    rng = np.random.default_rng(SEED)
    output = np.empty((draws, columns.shape[1]))
    for i in range(0, draws, 32):
        part = output[i:i+32]
        ids = rng.integers(n, size=(len(part), n))
        count = np.bincount((ids+np.arange(len(part))[:, None]*n).ravel(),
                            minlength=len(part)*n).reshape(len(part), n)
        part[:] = np.einsum("bi,ij->bj", count.astype(float), columns, optimize=False)/n
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite resampled statistic")
    return np.quantile(output, [.025, .975], axis=0).T.tolist()


def run(work):
    def guard():
        if any((work/name/"STOP").exists() for name in ("v63/control", "v64", "v64/priority")):
            raise SystemExit("Stop requested")
    guard()
    panel = read(check(ROOT/"v63-size-panels.json", PANELS))
    groups, entropy, lookup = signals(work)
    results, seeds, diffs, targets = {}, {}, [], []
    for name in SIZES:
        guard()
        seeds[name], loss, hits = measurements(work, name, panel)
        weights = priorities(loss, groups, entropy, lookup)
        results[name], increments = compare(weights, loss[5]-loss[10], hits[10]-hits[5])
        diffs.extend(increments)
        targets.extend(metric for rules in results[name].values() for metric in rules.values())
    guard()
    for field, bounds in zip(targets, intervals(diffs), strict=True):
        field["excess_ci95"] = bounds
    def good(row):
        return ((row["loss"]["share"] or 0) >= .65 and row["loss"]["excess_ci95"][0] > 0
                and row["hits"]["excess"] >= 0)
    eligible = [k for k in results["book"] if all(good(results[name][k]) for name in SIZES)]
    guard()
    return dict(role="development", measurements=PANELS, panel=SOURCES[DEV], params=SIZES, seeds=seeds,
                boards=BOARDS, groups=np.bincount(groups, minlength=4).tolist(), code=digest(Path(__file__)),
                budgets=[1, 5, 10], bootstrap=dict(seed=SEED, draws=DRAWS), results=results, eligible=eligible)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    args = p.parse_args()
    work = args.work.resolve()
    result = run(work)
    out = work/"v64/priority/report.json"
    out.parent.mkdir(exist_ok=True, parents=True)
    save(out, result)
    print(out, digest(out))
    print("Eligible", result["eligible"])
    for name, rows in result["results"].items():
        for key, row in rows.items():
            print(name, key, row["loss"]["share"], row["loss"]["excess_ci95"], row["hits"]["excess"])


if __name__ == "__main__":
    main()
