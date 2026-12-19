"""Compare progress on newly trained positions with progress on unseen archive positions."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import tempfile

import mlx.core as mx
import numpy as np

from benchmarks.data import rev2_cache as cache
from benchmarks.data.rev2_openings import views
from benchmarks.data.teacher_cache import compiled_teacher, legal_targets
from benchmarks.evaluation.rev2_matches import L1, digest, l1_long, read, save
from benchmarks.reporting import rev2_revisit as revisit, rev2_size as sizes
from benchmarks.reporting.rev2_comparison import paired
from benchmarks.reporting.rev2_gate import MANIFEST, contract_data
from benchmarks.training.rev2 import load_inputs, load_model
from benchmarks.training.scale_screen import evaluate


PANELS = {"4-5m": (8, 9), "9-10m": (18, 19), "10-11m": (20, 21)}
PER_BLOCK = 4096
SEED = 625321


def unique_indices(groups, exposures, take):
    """Use only placements appearing once where expected or nowhere for the unseen panel."""
    selected, skipped = {}, {}
    for i, group in groups.items():
        expected = Counter({i: 1}) if i < 20 else Counter()
        ids = [j for j, key in enumerate(group) if exposures[key] == expected]
        if len(ids) < take:
            raise ValueError("Insufficient unique samples")
        selected[i] = ids[:take]
        skipped[str(i)] = ids[take-1]+1-take
    return selected, skipped


def sample(work, guard):
    """Sample within adjacent source blocks and check all four orientations against training."""
    folder = work / "v61/data"
    shards = read(cache.check(folder/"manifest20.json", MANIFEST))["shards"]
    panels, stamps, matches, groups, data, order = {}, {}, {}, {}, {}, {}
    exposures = {}
    for panel, blocks in PANELS.items():
        for i in blocks:
            guard()
            rows = cache.source(work, i)
            if len(rows["x"]) != cache.BLOCK:
                raise ValueError("Incomplete source block")
            rng = np.random.default_rng([SEED, i])
            first = rng.choice(cache.BLOCK, PER_BLOCK, replace=False)
            extra = rng.choice(np.setdiff1d(np.arange(cache.BLOCK), first), 256, replace=False)
            order[i] = np.concatenate([first, extra])
            data[i] = {k: rows[k][order[i]] for k in cache.FIELDS}
            groups[i] = []
            for x in data[i]["x"]:
                keys = set(views(x.tobytes()))
                key = min(keys)
                groups[i].append(key)
                exposures[key] = Counter()
                matches.update(dict.fromkeys(keys, key))
    if len(shards) != 20:
        raise ValueError("Expected a 10M source")
    for i, shard in enumerate(shards):
        guard()
        with np.load(cache.check(folder/shard["file"], shard["sha256"])) as f:
            if i in groups:
                for k in cache.FIELDS:
                    np.testing.assert_array_equal(f[k][order[i]], data[i][k], strict=True)
            for x in f["x"].view("V64").ravel().tolist():
                if x in matches:
                    exposures[matches[x]][i] += 1
    ids, skipped = unique_indices(groups, exposures, PER_BLOCK)
    for panel, blocks in PANELS.items():
        panels[panel] = {k: np.concatenate([data[i][k][ids[i]] for i in blocks]) for k in cache.FIELDS}
        for i in blocks:
            stamps[str(i)] = hashlib.sha256(order[i][ids[i]].astype("<i8").tobytes()).hexdigest()
    if len({groups[i][j] for i in groups for j in ids[i]}) != len(groups)*PER_BLOCK:
        raise ValueError("Selected positions overlap")
    return panels, stamps, skipped


def normalized(target):
    """Use the exact same float64 probabilities for entropy and cross-entropy."""
    raw = np.asarray(target, dtype=np.float64)
    if (raw.ndim != 2 or not len(raw) or not np.isfinite(raw).all()
            or (raw < 0).any() or not np.allclose(raw.sum(1), 1., atol=2e-6, rtol=0)):
        raise ValueError("Invalid training target")
    return raw / raw.sum(1, keepdims=True)


def divergence(loss, q):
    """KL(target || model) in nats on each board, excluding zero-probability terms."""
    if loss.shape != (len(q),):
        raise ValueError("Expected one cross-entropy per position")
    kl = loss + (q * np.log(np.where(q > 0, q, 1.))).sum(1)
    if not np.isfinite(kl).all() or (kl < -1e-5).any():
        raise ValueError("Invalid divergence")
    return kl


def summarize(series):
    """Positive gains indicate lower divergence. Pair on the same board within each sample."""
    results = {}
    for name, marks in series.items():
        scores = {k: {s: float(y.mean()) for s, y in p.items()} for k, p in marks.items()}
        if name == "repeat":
            results[name] = dict(kl=scores)
            continue
        gains = {s: marks["5"][s] - marks["10"][s] for s in PANELS}
        # These two samples have no board pairing. Resample them separately.
        a, b = (gains[k].mean(0) for k in ("9-10m", "10-11m"))
        saved = difference(a, b)
        results[name] = dict(kl=scores, new_minus_unseen=saved,
                             unseen_gain=paired(marks["5"]["10-11m"], marks["10"]["10-11m"]))
    results["repeat_minus_fresh"] = {s: paired(series["repeat"]["10"][s], series["blunder"]["10"][s])
                                      for s in PANELS}
    return results


def difference(a, b):
    if a.ndim != 1 or b.shape != a.shape or a.size < 2 or not np.isfinite([a, b]).all():
        raise ValueError("Expected two independent samples of the same length")
    rng = np.random.default_rng(SEED)
    samples = np.empty(20_000)
    for i in range(0, len(samples), 128):
        rows = samples[i:i+128]
        rows[:] = a[rng.integers(len(a), size=(len(rows), len(a)))].mean(1)
        rows -= b[rng.integers(len(b), size=(len(rows), len(b)))].mean(1)
    return dict(change=float(a.mean()-b.mean()), ci95=np.quantile(samples, [.025, .975]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "contract"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    work, pin = args.work.resolve(), args.contract_sha256
    folder = work / "v63/size"
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550 * 2**20)

    def guard():
        if any(p.exists() for p in (folder/"STOP", work/"v63/control/STOP", work/"v27/control/STOP")):
            raise SystemExit("Stop requested")

    guard()
    plan, players, _ = sizes.design(work, args.contract, pin, guard)
    if read(cache.check(folder/"plan.json", args.plan_sha256)) != plan:
        raise ValueError("Different size plan")
    spec = contract_data(args.contract, pin)
    replay = revisit.players(work, work/"v63/revisit"/pin, spec)
    players["repeat", 10] = [f/"model.safetensors" for f in replay["repeat"]]
    raw, stamps, skipped = sample(work, guard)
    teacher = cache.check(work/"v23/kilroy/weights.safetensors", L1)
    predict = compiled_teacher(l1_long(teacher, square_logits=True))
    data = {}
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        for name, rows in raw.items():
            target = legal_targets(predict, rows, batch=64, check=guard)
            file = Path(tmp) / f"{name}.npz"
            np.savez(file, **rows, teacher=target)
            data[name] = load_inputs(file, len(target), .8)
            data[name][4] = normalized(data[name][4])
    series = {}
    for (size, mark), weights in players.items():
        if size == "pawn":
            continue
        out = {k: [] for k in PANELS}
        for path in weights:
            guard()
            model = load_model(path)
            for name, panel in data.items():
                _, values = evaluate(model, panel, raw[name]["score"], 128)
                out[name].append(divergence(values["loss"], panel[4]))
        series.setdefault(size, {})[str(mark)] = {key: np.stack(rows) for key, rows in out.items()}
        print(size, mark, "verified", flush=True)
    guard()
    results = summarize(series)
    save(folder/"generalization.json",
         dict(plan=args.plan_sha256, code=digest(Path(__file__)), seed=SEED, per_block=PER_BLOCK, ids=stamps,
              panels={k: list(v) for k, v in PANELS.items()}, skipped=skipped,
              sources=cache.PINS, training=MANIFEST, teacher=L1,
              replay=[digest(p) for p in players["repeat", 10]], results=results))


if __name__ == "__main__":
    main()
