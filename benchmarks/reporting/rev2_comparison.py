"""Compare two matched series on the same development positions, paired by board."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.evaluation.rev2_matches import digest, read, save

SAMPLES = 20_000
SEED = 610249


def paired(candidate, reference, *, seed=SEED, samples=SAMPLES):
    """Both arrays are seeds by boards. Resample boards after averaging seeds."""
    a, b = (np.asarray(x, dtype=np.float64) for x in (candidate, reference))
    if (a.shape != b.shape or a.ndim != 2 or not a.size or not np.isfinite(a).all()
            or not np.isfinite(b).all() or samples < 1):
        raise ValueError("Expected aligned finite measurements")
    diff = a - b
    means = diff.mean(axis=0)
    rng = np.random.default_rng(seed)
    changes = np.empty(samples)
    for i in range(0, samples, 128):
        rows = changes[i:i + 128]
        rows[:] = means[rng.integers(len(means), size=(len(rows), len(means)))].mean(axis=1)
    return dict(cases=a.shape[1], candidate=float(a.mean()), reference=float(b.mean()),
                change=float(means.mean()), ci95=np.quantile(changes, [.025, .975]).tolist(),
                by_seed=diff.mean(axis=1).tolist(), draws=samples, seed=seed)


def check_match(a, b):
    for key in ("size", "seed", "positions", "batch", "steps", "warmup", "optimizer", "precision",
                "mlx", "dev_sha256", "shards", "init"):
        if a[key] != b[key]:
            raise ValueError(f"Unmatched {key}")
    for record in (a, b):
        rows, updates = 0, 0
        for shard, item in zip(record["shards"], record["curve"], strict=True):
            rows += shard["rows"]
            updates += (shard["rows"] + record["batch"] - 1) // record["batch"]
            if (rows, updates) != (item["positions"], item["step"]):
                raise ValueError("Inconsistent training cursor")
        if (rows, updates) != (record["positions"], record["steps"]):
            raise ValueError("Incomplete run")
    if [c["order"] for c in a["curve"]] != [c["order"] for c in b["curve"]]:
        raise ValueError("Different training order")


def timed_loss(candidate, archive, manifest):
    """Compare loss when the faster arm finishes. Charge all teacher calls up front.

    Times include optimizer updates and the indicated share of cached teacher inference.
    Only interpolate between measured development points within a fit.
    """
    check_match(candidate, archive)
    if candidate.get("labels_sha256"):
        raise ValueError("Report external teacher cost separately from L1 timings")
    if archive["blend"] or not candidate["blend"]:
        raise ValueError("Expected a teacher student and an archive control")
    shards = manifest["shards"][:len(candidate["shards"])]
    if [{k: s[k] for k in ("file", "rows", "sha256")} for s in shards] != candidate["shards"]:
        raise ValueError("Timing manifest does not match training shards")
    costs = np.array([s["seconds"] for s in shards], dtype=float)
    if not np.isfinite(costs).all() or (costs <= 0).any():
        raise ValueError("Invalid teacher times")

    def points(fit):
        rows = fit["curve"]
        times = np.array([r["train_s"] for r in rows], dtype=float)
        if (not np.isfinite(times).all() or (times <= 0).any()
                or not np.isclose(times.sum(), fit["train_s"]) or "dev" not in rows[-1]):
            raise ValueError("Missing or inconsistent training measurements")
        probes = [(t, r["dev"]["ce"]) for t, r in zip(times.cumsum(), rows) if "dev" in r]
        if not np.isfinite(probes).all():
            raise ValueError("Invalid development loss")
        return np.array(probes).T

    (ta, a), (tb, b) = points(candidate), points(archive)
    used = np.ones(len(costs), dtype=bool)
    if candidate.get("teacher_adjustment") == "fade":
        weights = np.array([r["teacher_share"] for r in candidate["curve"]])
        if not np.isfinite(weights).all() or (weights < 0).any() or (weights > candidate["blend"]).any():
            raise ValueError("Invalid teacher schedule")
        used = weights > 0
    teacher = float(costs[used].sum())

    def at(cost):
        t = min(ta[-1] + cost, tb[-1])
        if t < ta[0] + cost or t < tb[0]:
            return None
        x, y = float(np.interp(t, ta + cost, a)), float(np.interp(t, tb, b))
        return dict(seconds=float(t), candidate=x, archive=y, change=x - y)

    return dict(seed=candidate["seed"], teacher_s=teacher, updates=at(0.),
                shared_six=at(teacher / 6), single=at(teacher))


def load(folder):
    meta = read(folder / "model.json")
    path = folder / "predictions.npz"
    if (digest(path) != meta["predictions_sha256"]
            or digest(folder / "model.safetensors") != meta["weights_sha256"]):
        raise ValueError(f"Altered checkpoint or measurements in {folder}")
    with np.load(path) as data:
        hits, losses = data["hit"], data["loss"]
    if (hits.dtype != np.bool_ or hits.ndim != 1 or losses.shape != hits.shape
            or hits.sum() != meta["dev"]["hits"] or losses.mean() != meta["dev"]["ce"]):
        raise ValueError(f"Incorrect development counts in {folder}")
    return meta, hits, losses


def compare(candidate, reference):
    a, b = ([load(p) for p in group] for group in (candidate, reference))
    if not a or len(a) != len(b):
        raise ValueError("Missing run")
    for (x, *_), (y, *_) in zip(a, b, strict=True):
        check_match(x, y)
    for group in (a, b):
        for key in ("size", "variant", "params", "passes", "positions", "batch", "steps", "warmup",
                    "optimizer", "precision", "mlx", "blend", "dev_sha256", "shards", "teacher_adjustment",
                    "labels_sha256", "teacher_export", "auxiliary", "auxiliary_weight", "arm"):
            if any(meta.get(key) != group[0][0].get(key) for meta, *_ in group):
                raise ValueError(f"Inconsistent {key} across seeds")
        for key in ("seed", "weights_sha256"):
            if len({rec[key] for rec, *_ in group}) != len(group):
                raise ValueError(f"Repeated {key}")

    def describe(group):
        fits = [item[0] for item in group]
        return dict(params=fits[0]["params"], variant=fits[0]["variant"], blend=fits[0]["blend"],
                    **{key: fits[0][key] for key in ("labels_sha256", "teacher_export", "auxiliary",
                                                    "auxiliary_weight") if key in fits[0]},
                    teacher_adjustment=fits[0].get("teacher_adjustment", "raw"),
                    ce=[r["dev"]["ce"] for r in fits], hits=[r["dev"]["hits"] for r in fits],
                    train_s=[r["train_s"] for r in fits], weights=[r["weights_sha256"] for r in fits])

    return dict(seeds=[r["seed"] for r, *_ in a], positions=a[0][0]["positions"],
                dev_sha256=a[0][0]["dev_sha256"], candidate=describe(a), reference=describe(b),
                hits=paired([x[1] for x in a], [x[1] for x in b]),
                loss=paired([x[2] for x in a], [x[2] for x in b]))


def advance(plain, control):
    """Decision rule for the three-seed lookup and attention screens."""
    if (plain["seeds"] != [6121, 6122, 6123] or plain["seeds"] != control["seeds"]
            or plain["candidate"] != control["candidate"] or plain["reference"]["variant"] != "echo"
            or any(r["positions"] != 65536 for r in (plain, control))):
        raise ValueError("Expected the same candidate in both three-seed screens")
    return (plain["loss"]["change"] <= -.010 and plain["hits"]["change"] >= -.002
            and all(r["loss"]["ci95"][1] < 0 and sum(d < 0 for d in r["loss"]["by_seed"]) >= 2
                    for r in (plain, control)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("candidate", "reference", "control"):
        p.add_argument("--" + key, nargs="+", type=Path, required=key != "control")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = dict(comparison=compare(a.candidate, a.reference))
    if a.control:
        result["control"] = compare(a.candidate, a.control)
        result["advance"] = advance(result["comparison"], result["control"])
    save(a.out, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
