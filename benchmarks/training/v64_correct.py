"""Match edited and ordinary CPU updates from frozen 10M Book, seed 6221."""

import argparse
import hashlib
from pathlib import Path
from time import monotonic

import numpy as np

from benchmarks.data.rev2_cache import BLOCK, check
from benchmarks.data.v64_correct import (BASE, FIELDS, cpu, exposed, families, guard, index,
                                        load, parent, root, source, store)
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting.v64_correct_audit import measured, stable


TRAIN = tuple(range(2, 10))
EVAL = (10, 11)
POSITIONS, EDITS, RATE, BATCH = 32768, 4096, .00001, 128
SEEDS = (640123, 640124)
ARMS = ("edited", "unedited", "replay")
DRAW, TEST_DRAW = 640122, 640125
PANEL = (1681, 4096)  # All eligible hard cases after excluding original placements.
RECORD = (*FIELDS, "score", "teacher", "shard", "source_row", "family", "late")


def select(data, mask):
    return {k: data[k][mask] for k in RECORD}


def concatenate(groups):
    return {k: np.concatenate([group[k] for group in groups]) for k in RECORD}


def swap(target, teacher, scores, count):
    """Exchange exactly two probabilities per selected row. Preserve all other slots."""
    if not 0 < count <= len(target) or target.shape != scores.shape or teacher.shape != target.shape:
        raise ValueError("Mismatched arrays or edit count")
    rows = np.arange(count)
    a = teacher[:count].argmax(1)
    b = scores[:count].argmax(1)
    before = scores[rows, a]
    if (not np.array_equal(a, target[:count].argmax(1)) or (before < 0).any()
            or not (scores[rows, b] - before > .10).all()
            or not (target[rows, a] > target[rows, b]).all()):
        raise ValueError("Unverified or ambiguous target swap")
    edited = target.copy()
    edited[rows, a], edited[rows, b] = target[rows, b], target[rows, a]
    if not np.array_equal(edited[:count].argmax(1), b):
        raise ValueError("Swap did not transfer the favorite")
    return edited


def random_rows(work, shards, n, rng, excluded, *, broad=False):
    """Sample at random before filtering. Keep the first n eligible rows in draw order."""
    from benchmarks.training.rev2 import load_inputs

    keys = index(work)
    # Surplus candidates cover prior exposure. Do not top up from earlier shards.
    draws = rng.choice(len(shards)*BLOCK, n*4, replace=False)
    parts, positions = [], []
    for offset, shard in enumerate(shards):
        guard(work)
        path, stamp = source(work, shard)
        if read(root(work, broad)/f"samples/{shard:03d}.json")["source"] != stamp:
            raise ValueError("Sample and scale input differ")
        order = np.flatnonzero(draws//BLOCK == offset)
        ids = draws[order] % BLOCK
        with np.load(path) as z:
            subset = {k: z[k][ids] for k in ("x", "aux", "m", "score", "teacher")}
        subset["family"] = families(subset["x"], subset["aux"])
        subset["source_row"] = ids
        subset["shard"] = np.full(len(ids), shard, dtype=np.int32)
        subset["late"] = (subset["x"] != 0).sum(1) <= 12
        keep = ~exposed(keys, subset["family"]) & ~np.isin(subset["family"], excluded)
        for key, field in zip(FIELDS, load_inputs(path, BLOCK, .8), strict=True):
            if key not in subset:
                subset[key] = np.asarray(field)[ids]
        parts.append(select(subset, keep))
        positions.append(order[keep])
    kept = np.concatenate(positions)
    if len(kept) < n:
        raise ValueError("Not enough distinct unseen ordinary positions")
    return select(concatenate(parts), np.argsort(kept)[:n])


def check_data(data, length):
    if (len(data["x"]) != length or any(len(a) != length for a in data.values())
            or (data["target"][~data["legal"]] != 0).any()
            or not np.allclose(data["target"].sum(1), 1., rtol=0., atol=2e-6)
            or not np.array_equal(data["score"].max(1), data["value"])
            or not np.array_equal(data["family"], families(data["x"], data["aux"]))):
        raise ValueError("Invalid sample tensor or target")


def prepare(work, test=False):
    cpu()
    guard(work)
    out = root(work)
    audit = read(out/"audit.json")
    if not audit["advance"] or audit["parent"] != BASE:
        raise ValueError("Supply gate did not pass")
    shards, seed = (EVAL, TEST_DRAW) if test else (TRAIN, DRAW)
    n, background = PANEL if test else (EDITS, POSITIONS)
    path = out/("eval.npz" if test else "train.npz")
    inputs = {str(i): digest(out/f"samples/{i:03d}.json") for i in shards}
    grades = {} if test else {str(i): digest(out/f"grades/{i:03d}/verified.json") for i in shards}
    spec = dict(parent=BASE, audit=digest(out/"audit.json"), seed=seed, inputs=inputs,
                grades=grades, selected=n, background=background)
    if path.with_suffix(".json").exists():
        report = read(path.with_suffix(".json"))
        if any(report[k] != v for k, v in spec.items()):
            raise ValueError("Different draws, source or grades")
        check(path, report["sha256"])
        return path
    rng = np.random.default_rng(seed)
    available, positive = {}, []
    for shard in shards:
        guard(work)
        if test:
            data = load(out/f"samples/{shard:03d}.npz")
            pick = data["persistent"] & ~data["seen"] & (data["book"] == data["teacher"].argmax(1))
        else:
            data, points = measured(work, shard)
            pick = stable(points["archive"] - points["teacher"])
            if not (data["persistent"][pick] & ~data["seen"][pick]
                    & (data["book"][pick] == data["teacher"][pick].argmax(1))).all():
                raise ValueError("Wrong pool of corrections")
        available[str(shard)] = int(pick.sum())
        positive.append(select(data, pick))
    pool = concatenate(positive)
    if len(pool["x"]) < n or len(np.unique(pool["family"])) != len(pool["family"]):
        raise ValueError("Insufficient distinct hard positions")
    selected = select(pool, rng.choice(len(pool["x"]), n, replace=False))
    excluded = selected["family"][:0] if test else selected["family"]
    ordinary = random_rows(work, shards, background, rng, excluded)
    combined = concatenate([selected, ordinary])
    check_data(combined, n+background)
    overlap = n+background-len(np.unique(combined["family"]))
    if overlap and not test:
        raise ValueError("Training samples intersect")
    if test:
        training = load(out/"train.npz")
        if np.intersect1d(training["family"], combined["family"]).size:
            raise ValueError("Training and evaluation samples intersect")
    elif exposed(index(work), combined["family"]).any():
        raise ValueError("Parent trained on an update position")
    store(path, combined, dict(**spec, available=available, overlapping_cases=overlap,
                               late_selected=int(selected["late"].sum()),
                               late_ordinary=int(ordinary["late"].sum())))
    print(path.name, available, "overlap", overlap, flush=True)
    return path


def move_mass(target, teacher, scores, count):
    """Remove four fifths of the inferior move's probability, preserving all other moves."""
    if not 0 < count <= len(target) or target.shape != scores.shape or teacher.shape != target.shape:
        raise ValueError("Mismatched arrays or edit count")
    rows = np.arange(count)
    a = teacher[:count].argmax(1)
    b = scores[:count].argmax(1)
    before = scores[rows, a]
    if not ((before < 0) | (scores[rows, b] - before > .10)).all() or (a == b).any():
        raise ValueError("Expected a missing score or a substantial recorded gap")
    result = target.copy()
    change = .8*target[rows, a]
    result[rows, a] -= change
    result[rows, b] += change
    if (not np.allclose(result.sum(1), 1., rtol=0., atol=2e-6)
            or not (result[rows, b] > result[rows, a]).all()):
        raise ValueError("Invalid mass transfer")
    return result


def training_data(data, arm, *, count=EDITS, total=POSITIONS, broad=False):
    if arm not in ARMS or len(data["x"]) != count+total:
        raise ValueError("Invalid training split")
    # The tail of each training tensor holds the identical ordinary background.
    rows = np.arange(total)
    if arm == "replay":
        rows[:count] = np.arange(total, total+count)
    selected = {k: data[k][rows] for k in FIELDS}
    if arm == "edited":
        transform = move_mass if broad else swap
        selected["target"] = transform(selected["target"], data["teacher"][rows], data["score"][rows], count)
    for key in ("x", "aux", "m"):
        selected[key] = selected[key].astype(np.int32)
    return selected


def model_path(work, arm, seed, *, broad=False):
    return root(work, broad)/f"models/{arm}-{seed}/model.safetensors"


def fit(work, path, data, seed, arm, *, broad=False):
    import mlx.core as mx
    from benchmarks.training.rev2 import fingerprint, load_model
    from benchmarks.training.rev2_adapt import update
    from gep.training.scale_core import policy_loss

    guard(work)
    if mx.default_device() != mx.cpu:
        raise RuntimeError("This pilot requires CPU")
    order = np.random.default_rng(seed).permutation(POSITIONS).astype(np.int32)
    inputs = training_data(data, arm, broad=broad)
    spec = dict(inference="rev2", size="book", variant="echo", passes=2, params=982214,
                parent=BASE, seed=seed, arm=arm, positions=POSITIONS, batch=BATCH, rate=RATE,
                optimizer="adam", precision="fp32", device="cpu", mlx=mx.__version__,
                selected=EDITS if arm != "replay" else 0, train_sha256=digest(path),
                order=hashlib.sha256(order).hexdigest(), target_sha256=hashlib.sha256(
                    np.ascontiguousarray(inputs["target"])).hexdigest())
    if broad:
        spec["study"] = "broad"
    target = model_path(work, arm, seed, broad=broad)
    record = target.with_suffix(".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    if record.exists():
        actual = read(record)
        if any(actual[k] != v for k, v in spec.items()):
            raise ValueError("Attempt to change an existing trial")
        check(target, actual["weights_sha256"])
        return

    def objective(*args):
        return policy_loss(*args, full=False)

    initialized = load_model(parent(work))
    start = monotonic()
    calls = 0

    def tick():
        nonlocal calls
        guard(work)
        if calls % 32 == 0:
            print(arm, seed, calls, "of", POSITIONS//BATCH, round(monotonic()-start, 1), flush=True)
        calls += 1

    stats = update(initialized, inputs, [inputs["target"], inputs["value"]], objective, order,
                   rate=RATE, batch=BATCH, check=tick)
    if calls != POSITIONS//BATCH or stats["steps"] != calls:
        raise ValueError("Wrong update count")
    initialized.save_weights(str(target))
    restored = load_model(parent(work))
    restored.load_weights(str(target), strict=True)
    if fingerprint(initialized.parameters()) != fingerprint(restored.parameters()):
        raise ValueError("Round trip changed weights")
    save(record, dict(**spec, **stats, weights_sha256=digest(target)))
    print(arm, seed, stats, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--stage", choices=("pack", "fit", "test"), required=True)
    p.add_argument("--broad", action="store_true")
    args = p.parse_args()
    cpu()
    if args.broad:
        from benchmarks.data.v64_correct_broad import prepare as prepare_broad

        path = prepare_broad(args.work, test=args.stage == "test")
    else:
        path = prepare(args.work, test=args.stage == "test")
    if args.stage == "fit":
        import mlx.core as mx
        data = load(path)
        check_data(data, POSITIONS+EDITS)
        for i, seed in enumerate(SEEDS):
            for arm in ARMS if not i else reversed(ARMS):
                fit(args.work, path, data, seed, arm, broad=args.broad)
                mx.clear_cache()


if __name__ == "__main__":
    main()
