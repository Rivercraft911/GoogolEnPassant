"""Read frozen Book action evidence and test corrections on matched placements."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.data.v64_correct import BASE, cpu, guard, load, root, store
from benchmarks.data.v64_correct_readout import select
from benchmarks.evaluation.rev2_matches import digest, read, save


MARGIN, D, RIDGE, SHUFFLES = 5, 69, .05, 32


class Capture:
    """Observe both policy branches during the original Echo forward call."""

    def __init__(self, model):
        self.model = model

    def __getattr__(self, key):
        return getattr(self.model, key)

    def pq(self, x):
        self.q = self.model.pq(x)
        return self.q

    def pk(self, x):
        self.k = self.model.pk(x)
        return self.k


def confidence_features(logits):
    gap = logits.max(1, keepdims=True)-logits
    p = np.exp(-gap)
    p /= p.sum(1, keepdims=True)
    clipped = np.minimum(gap, 8.)
    top = np.arange(logits.shape[1]) == logits.argmax(1, keepdims=True)
    return np.stack([top, p, clipped, clipped**2, clipped*p.max(1, keepdims=True)], axis=-1)


def features(work, net, data, logits):
    import mlx.core as mx
    from gep.models.echo import EchoModel

    if mx.default_device() != mx.cpu:
        raise RuntimeError("The frozen readout test requires CPU")
    capture, parts = Capture(net), []
    for i in range(0, len(logits), 64):
        guard(work)
        args = [mx.array(data[k][i:i+64]) for k in ("x", "aux", "m", "legal")]
        z, _, _, hidden = EchoModel.__call__(capture, *args, with_hidden=True)
        np.testing.assert_allclose(np.asarray(z), logits[i:i+64], rtol=1e-5, atol=3e-5)
        parts.append(np.asarray(mx.concatenate([hidden, capture.q*capture.k], axis=-1)))
    result = np.concatenate([confidence_features(logits), np.concatenate(parts)], axis=-1)
    if result.shape != (*logits.shape, D) or not np.isfinite(result).all():
        raise ValueError("Missing latent action features")
    return result.astype(np.float64)


def fit(x, y):
    """Minimize convex ridge logistic loss. Fold the training scales into the output."""
    if len(x) != len(y) or not len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Missing or invalid training pairs")
    scale = np.maximum(np.sqrt(np.mean(x*x, axis=0)), 1e-8)
    x = x/scale
    w = np.zeros(x.shape[1])

    def loss(v):
        z = np.einsum("ij,j->i", x, v)
        return np.mean(np.logaddexp(0., z)-y*z)+RIDGE*np.sum(v*v)/2

    for _ in range(32):
        p = np.exp(-np.logaddexp(0., -np.einsum("ij,j->i", x, w)))
        grad = np.einsum("ij,i->j", x, p-y)/len(y)+RIDGE*w
        if np.max(np.abs(grad)) < 1e-7:
            return w/scale
        hessian = np.einsum("ij,ik,i->jk", x, x, p*(1.-p))/len(y) + RIDGE*np.eye(len(w))
        step = np.linalg.solve(hessian, grad)
        for _ in range(20):
            if loss(w-step) <= loss(w):
                break
            step *= .5
        w -= step
    raise ValueError("The readout did not converge")


def fit_all(work, design, positive):
    if not positive[::2].all() or positive[1::2].any() or len(positive) % 2:
        raise ValueError("Expected error and counterexample within each pair")
    weights = {"latent": fit(design, positive.astype(float)),
               "margin": np.pad(fit(design[:, :MARGIN], positive.astype(float)), (0, D-MARGIN))}
    rng = np.random.default_rng(640332)
    shuffled = []
    for _ in range(SHUFFLES):
        guard(work)
        y = positive.reshape(-1, 2).copy()
        swap = rng.choice(len(y), len(y)//2, replace=False)
        y[swap] = y[swap, ::-1]
        shuffled.append(fit(design, y.ravel().astype(float)))
    weights["shuffled"] = np.stack(shuffled)
    return weights


def decisions(logits, legal, t, a, residual):
    """Choose among all legal moves. The pair is used only to grade that choice."""
    selected = np.where(legal, logits+residual, -np.inf).argmax(1)
    repaired = selected[::2] == a[::2]
    spoiled = selected[1::2] != t[1::2]
    other = (selected != t) & (selected != a)
    idx = np.arange(len(a))
    diff = residual[idx, a]-residual[idx, t]
    rank = diff[::2]-diff[1::2]
    return dict(repair=repaired, spoil=spoiled, net=repaired.astype(float)-spoiled,
                third_on_errors=other[::2], third_on_controls=other[1::2],
                pair_separation=(rank > 0)+.5*(rank == 0))


def summarize(rows, test):
    points = {k: float(v.mean()) for k, v in rows.items()}
    n = len(rows["net"])
    record = dict(pairs=n, means=points, totals={k: float(v.sum()) for k, v in rows.items()})
    if test:
        rng = np.random.default_rng(640333)
        draws = rng.multinomial(n, np.full(n, 1./n), size=20_000)
        values = np.einsum("ij,jk->ik", draws, np.stack(list(rows.values()), axis=1))/n
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite paired bootstrap")
        intervals = np.quantile(values, [.025, .975], axis=0)
        record["ci95"] = {key: bounds.tolist() for key, bounds in zip(rows, intervals.T, strict=True)}
    return record


def compare(logits, h, legal, t, a, weights, *, test):
    results, per_shuffle = {}, []
    for key, w in weights.items():
        runs = [decisions(logits, legal, t, a, np.einsum("ijk,k->ij", h, v)) for v in np.atleast_2d(w)]
        results[key] = {k: np.mean([r[k] for r in runs], axis=0) for k in runs[0]}
        if key == "shuffled":
            per_shuffle = [float(r["net"].mean()) for r in runs]
    for ctrl in ("margin", "shuffled"):
        for metric in ("net", "pair_separation"):
            results["latent"][f"{metric}_vs_{ctrl}"] = results["latent"][metric]-results[ctrl][metric]
    summary = {k: summarize(r, test) for k, r in results.items()}
    summary["shuffled"]["net_by_fit"] = per_shuffle
    return summary


def verdict(train, test):
    m, ci = test["means"], test["ci95"]
    checks = dict(sample=train["pairs"] >= 96 and test["pairs"] >= 48, repair=m["repair"] >= .20,
                  spoil=m["spoil"] <= .10, net=m["net"] >= .10,
                  clear=all(ci[k][0] > 0 for k in ("net", "net_vs_margin", "net_vs_shuffled")))
    return dict(advance=all(checks.values()), checks=checks)


def run(work):
    cpu()
    guard(work)
    previous = [root(work, b)/"result.json" for b in (False, True)]
    if any(read(p)["decision"]["advance"] for p in previous):
        raise ValueError("Revisit the successful pilot first")
    folder = root(work)/"readout"
    folder.mkdir(exist_ok=True)
    net, data, logits, supply = select(work)
    h = features(work, net, data, logits)
    t, a = data["favorite"], data["alternate"]
    cut = 2*supply["train"]["pairs"]
    idx = np.arange(cut)
    design = h[idx, a[:cut]]-h[idx, t[:cut]]
    guard(work)
    weights = fit_all(work, design, data["positive"][:cut])
    path = folder/"weights.npz"
    if path.with_suffix(".json").exists():
        earlier = load(path)
        for k, values in weights.items():
            np.testing.assert_allclose(earlier[k], values, atol=1e-9)
    else:
        store(path, weights, dict(parent=BASE, placements=supply["train"]["placements_sha256"]))
    result = dict(parent=BASE, params=982214+D, ridge=RIDGE, weights=digest(path),
                  source_reports=[digest(p) for p in previous], supply=supply)
    for name, ix in (("train", slice(0, cut)), ("test", slice(cut, None))):
        guard(work)
        result[name] = compare(logits[ix], h[ix], data["legal"][ix], t[ix], a[ix], weights,
                               test=name == "test")
    result["decision"] = verdict(result["train"]["latent"], result["test"]["latent"])
    save(folder/"result.json", result)
    print(supply["train"], supply["test"])
    print(result["test"]["latent"], result["decision"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    run(p.parse_args().work)
