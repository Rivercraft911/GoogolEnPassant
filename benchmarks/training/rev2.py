"""Run a matched Rev 2 trial over an ordered list of verified training shards."""
import argparse
from functools import lru_cache, partial
import hashlib
import json
from pathlib import Path
from time import monotonic

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np

from benchmarks.data import rev2_labels as labels
from benchmarks.models.rev2 import build
from benchmarks.training import rev2_regret as regret
from benchmarks.training.scale_screen import evaluate
from gep.models.backbone import count_params
from gep.training.core import digest, labeled, save_json
from gep.training.scale_core import Trainer, run_steps, save_tensors


def read(path):
    return json.loads(path.read_text())


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"File changed: {path}")
    return path


def fingerprint(weights, *, common=False):
    h = hashlib.sha256()
    for k, x in sorted(tree_flatten(weights)):
        if common and (k == "pair" or k.startswith(("feedback_", "experiment_"))):
            continue
        h.update(k.encode())
        h.update(np.asarray(x).tobytes())
    return h.hexdigest()


def load_model(path):
    """Read only a complete inference checkpoint with the correct recurrence."""
    path = Path(path)
    record = read(path.with_suffix(".json"))
    if record["inference"] != "rev2" or path.suffix != ".safetensors":
        raise ValueError("Expected Rev 2 inference weights")
    checked(path, record["weights_sha256"])
    model = build(record["size"], record["variant"])
    if model.passes != record["passes"] or count_params(model) != record["params"]:
        raise ValueError("Inconsistent model metadata")
    model.load_weights(str(path), strict=True)
    model.eval()
    return model


def alter_policy(teacher, scored, legal, archive, method, seed):
    """Keep legal support fixed while isolating the information in missing scores."""
    if method == "raw":
        return teacher
    if method == "redistribute":
        known_mass = np.where(scored, teacher, 0.).sum(axis=1, keepdims=True)
        return np.where(scored, known_mass * archive, teacher)
    if method != "permute":
        raise ValueError("Unknown teacher adjustment")
    rng = np.random.default_rng(seed)
    result = teacher.copy()
    for start in range(0, len(teacher), 8192):
        chunk = slice(start, start + 8192)
        unknown = legal[chunk] & ~scored[chunk]
        # Shuffle only the eligible slots. Gather them into the first k columns,
        # then fill exactly the same k slots in their original legal order.
        order = np.argsort(np.where(unknown, rng.random(unknown.shape), 2.), axis=1)
        k = unknown.sum(axis=1, keepdims=True)
        values = np.take_along_axis(teacher[chunk], order, axis=1)
        result[chunk][unknown] = values[np.arange(values.shape[1]) < k]
    return result


def load_inputs(path, n, blend, method="raw", seed=0, *, label_key=None):
    data = labeled(path)
    if n > len(data[0]) or n < 1 or not 0 <= blend <= 1:
        raise ValueError("Invalid shard size or teacher weight")
    if blend:
        legal = np.asarray(data[3])
        with np.load(path, allow_pickle=False) as src:
            if label_key is not None:
                soft = labels.unpack(label_key, legal)
            else:
                soft = src["teacher"]
                labels.validate(soft, legal)
            if method != "raw":
                scored = src["score"] >= 0
        archive = np.asarray(data[4])
        if method != "raw":
            soft = alter_policy(soft, scored, legal, archive, method, seed)
        data[4] = mx.array(blend * soft + (1. - blend) * archive)
    elif method != "raw":
        raise ValueError("Adjustments require teacher labels")
    return [a[:n] for a in data]


@lru_cache(maxsize=4)
def cached_inputs(path, sha256, n, blend, label_key=None):
    """Reuse immutable arrays across seeds on a worker. Key on verified file contents."""
    return tuple(load_inputs(path, n, blend, label_key=label_key))


def select(manifest, limit):
    spec = read(manifest)
    chosen = []
    remaining = limit
    for item in spec["shards"]:
        if remaining <= 0:
            break
        n = min(remaining, item["rows"])
        chosen.append(dict(file=item["file"], sha256=item["sha256"], rows=n))
        remaining -= n
    hashes = [r["sha256"] for r in chosen]
    if limit < 1 or remaining or len(set(hashes)) != len(hashes) or any(r["rows"] < 1 for r in chosen):
        raise ValueError("Missing, empty or repeated training shards")
    return chosen, spec["dev"]


def teacher_share(blend, method, start, rows, positions):
    """Measure training progress at the midpoint of this shard."""
    if method != "fade":
        return blend
    if not 0 <= start < start + rows <= positions or not 0 < blend <= 1:
        raise ValueError("Invalid teacher schedule")
    remaining = 3 * positions - 4 * start - 2 * rows
    return blend * min(positions, max(0, remaining)) / positions


def verify_snapshots(out, curve, snapshots):
    """A complete shard cursor promises that any requested intermediate weights exist."""
    for row in curve:
        if row["positions"] in snapshots:
            folder = out / f"at-{row['positions']}"
            checked(folder / "model.json", row["snapshot_sha256"])
            checked(folder / "model.safetensors", read(folder / "model.json")["weights_sha256"])


def fit(manifest, dev, out, *, size, variant, seed, positions, blend, batch=128, warmup=32,
        method="raw", snapshots=(), order_seed=None, check=lambda: None, sync_every=8,
        preorder=False, cache_inputs=False, auxiliary="none", auxiliary_weight=None,
        label_manifest=None, labels_sha256=None, share_plateau=False, share_from=None, on_batch=None,
        on_state=None):
    """Each shard has its own final short batch. Resume only from a completed shard."""
    shuffle = seed if order_seed is None else order_seed
    if (batch < 1 or seed < 0 or shuffle < 0 or warmup < 1 or not 0 <= blend <= 1
            or auxiliary not in regret.ARMS
            or auxiliary_weight is not None and (auxiliary == "none" or auxiliary_weight != regret.WEIGHT)):
        raise ValueError("Invalid schedule")
    check()
    shards, dev_hash = select(manifest, positions)
    if label_manifest is not None and not blend:
        raise ValueError("Archive controls cannot use a teacher manifest")
    label_info, label_files = labels.bind(label_manifest, shards, labels_sha256)
    marks = sorted(set(snapshots))
    boundaries = np.cumsum([s["rows"] for s in shards[:-1]]).tolist()
    if any(mark not in boundaries for mark in marks):
        raise ValueError("Snapshots must fall on intermediate shard boundaries")
    checked(dev, dev_hash)
    dev_data = labeled(dev)
    with np.load(dev, allow_pickle=False) as archive:
        scores = archive["score"]
    out.mkdir(parents=True, exist_ok=True)
    steps = sum((r["rows"] + batch - 1) // batch for r in shards)
    factory = partial(build, size, variant)
    use_regret = auxiliary != "none"
    factory_train = partial(regret.attach, size, variant) if use_regret else factory
    new = partial(Trainer, variant, seed, steps, "muon", "bf16", warmup, model_factory=factory_train,
                  loss_fn=regret.objective if use_regret else None)
    t = new()
    params = t.size - (count_params(t.model.training_regret) if use_regret else 0)
    if params > {"blunder": 471028, "book": 999999, "holyhell": 10000000}[size]:
        raise ValueError("Exceeded the model size limit")
    spec = dict(inference="rev2", size=size, variant=variant, seed=seed, passes=t.model.passes,
                params=params, positions=positions, blend=blend, batch=batch, steps=steps, warmup=warmup,
                optimizer="muon", precision="bf16", mlx=mx.__version__, dev_sha256=dev_hash,
                shards=shards, init=fingerprint(regret.inference(t.params["weights"]), common=True),
                **label_info)
    if use_regret:
        spec.update(auxiliary=auxiliary, auxiliary_weight=regret.WEIGHT, training_params=t.size)
    if method != "raw":
        spec["teacher_adjustment"] = method
    if preorder or sync_every != 8:
        spec["batching"] = dict(preorder=preorder, sync_every=sync_every)
    if shuffle != seed:
        spec["order_seed"] = shuffle
    if marks:
        spec["snapshots"] = marks
    if share_from is not None and not share_plateau:
        raise ValueError("Extending a schedule requires a shared plateau")
    if share_plateau:
        from benchmarks.training import rev2_prefix
        inherited = rev2_prefix.prepare(spec, share_from, check)
    progress = out / "progress.json"
    final = out / "model.json"
    if final.exists():
        record = read(final)
        if (record.get("teacher_adjustment", "raw") != method or record.get("snapshots", []) != marks
                or record.get("auxiliary", "none") != auxiliary
                or any(record.get(k) != label_info.get(k) for k in ("labels_sha256", "teacher_export"))
                or record.get("order_seed", seed) != shuffle or record.get("batching") != spec.get("batching")
                or any(record.get(k) != v for k, v in spec.items())):
            raise ValueError("Existing run has a different specification")
        checked(out / "model.safetensors", record["weights_sha256"])
        checked(out / "predictions.npz", record["predictions_sha256"])
        verify_snapshots(out, record["curve"], marks)
        if share_plateau:
            rev2_prefix.validate(out, spec, record["curve"], inherited)
        return record
    curve = []
    if progress.exists():
        last = read(progress)
        if last["spec"] != spec:
            raise ValueError("Refusing to resume a different run")
        curve = last["curve"]
        verify_snapshots(out, curve, marks)
        if share_plateau:
            rev2_prefix.validate(out, spec, curve, inherited)
        t = new(resume=checked(out / last["state"], last["sha256"]))
        if t.step_number != sum((s["rows"] + batch - 1) // batch for s in shards[:len(curve)]):
            raise ValueError("Resume cursor disagrees with optimizer")
        if share_plateau:
            rev2_prefix.restore(t, curve[-1])
    elif share_plateau and inherited:
        curve = list(inherited)
        t = new(resume=share_from / "prefix.safetensors")
        rev2_prefix.restore(t, curve[-1])
    if on_state is not None and curve:
        on_state("loaded", t, dev_data)
    started = monotonic()
    for i, item in enumerate(shards):
        if i < len(curve):
            continue
        check()
        n = item["rows"]
        path = checked(manifest.parent / item["file"], item["sha256"])
        seen = sum(s["rows"] for s in shards[:i + 1])
        share = teacher_share(blend, method, seen - n, n, positions)
        label_key = label_files[i] if label_files else None
        if cache_inputs and method == "raw":
            train = cached_inputs(path, item["sha256"], n, share, label_key)
        else:
            train = load_inputs(path, n, share, "raw" if method == "fade" else method,
                                [seed, i, 610244], label_key=label_key)
        if use_regret:
            with np.load(path, allow_pickle=False) as source:
                gap = regret.targets(source["score"][:n], shuffle=auxiliary == "regret_shuffled",
                                     seed=[seed, i, 630137])
            train = [*train, mx.array(gap)]
            del gap
        order = np.random.default_rng([shuffle, i]).permutation(n).astype(np.int32)
        ids = mx.array(order)
        mx.eval(ids, train)
        start = monotonic()
        def monitor(step, end, block_losses):
            check()
            if on_batch is not None:
                on_batch(seen - n, end, monotonic() - start)
        losses = run_steps(t, train, ids, batch, callback=monitor, sync_every=sync_every, preorder=preorder)
        elapsed = monotonic() - start
        del train, ids
        expected = sum((s["rows"] + batch - 1) // batch for s in shards[:i + 1])
        if t.step_number != expected or len(losses) != (n + batch - 1) // batch:
            raise RuntimeError("Incomplete training step count")
        state = out / f"state-{i % 2}.safetensors"
        if on_state is not None:
            on_state("saving", t, dev_data)
        t.save(state)
        row = dict(positions=seen, step=expected, order=hashlib.sha256(order.tobytes()).hexdigest(),
                   train_s=elapsed, mean_batch_loss=losses.mean(0).tolist())
        if method == "fade":
            row["teacher_share"] = share
        if i == 0 or seen % 1_000_000 == 0 or seen == positions or seen in marks:
            probe = factory()
            probe.update(regret.inference(t.params["weights"]))
            row["dev"] = evaluate(probe, dev_data, scores, min(batch, 256))[0]
            del probe
        if seen in marks:
            folder = out / f"at-{seen}"
            folder.mkdir(exist_ok=True)
            weights = folder / "model.safetensors"
            save_tensors(weights, regret.inference(t.params["weights"]))
            note = dict(spec, schedule_positions=positions, schedule_steps=steps, positions=seen,
                        steps=expected, shards=shards[:i + 1], dev=row["dev"], weights_sha256=digest(weights))
            save_json(folder / "model.json", note)
            row["snapshot_sha256"] = digest(folder / "model.json")
        if share_plateau:
            rev2_prefix.capture(out, spec, row, state, t)
        curve.append(row)
        save_json(progress, dict(spec=spec, state=state.name, sha256=digest(state), curve=curve))
        print(out.name, seen, expected, round(n / elapsed), "boards/s", row.get("dev", {}), flush=True)
    if t.step_number != steps:
        raise RuntimeError("Schedule did not complete")
    weights = out / "model.safetensors"
    predictions = out / "predictions.npz"
    save_tensors(weights, regret.inference(t.params["weights"]))
    clone = factory()
    clone.load_weights(str(weights), strict=True)
    if (count_params(clone) != params
            or fingerprint(clone.parameters()) != fingerprint(regret.inference(t.params["weights"]))):
        raise ValueError("Weights changed on reload")
    stats, raw = evaluate(clone, dev_data, scores, min(batch, 256))
    if stats != curve[-1]["dev"]:
        raise ValueError("Reloaded predictions disagree")
    np.savez(predictions, **raw)
    record = dict(**spec, dev=stats, curve=curve, train_s=sum(r["train_s"] for r in curve),
                  last_session_s=monotonic() - started, weights_sha256=digest(weights),
                  predictions_sha256=digest(predictions))
    save_json(final, record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "dev", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--size", choices=("blunder", "book", "holyhell"), required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--positions", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--order-seed", type=int, help="Override the within-shard shuffle seed (27000 for V27)")
    p.add_argument("--blend", type=float, required=True)
    p.add_argument("--method", choices=("raw", "redistribute", "permute", "fade"), default="raw")
    p.add_argument("--auxiliary", choices=regret.ARMS, default="none")
    p.add_argument("--label-manifest", type=Path, help="Use a separate verified BT4 cache")
    p.add_argument("--labels-sha256", help="Expected digest of the BT4 manifest")
    p.add_argument("--snapshots", nargs="+", type=int, default=[])
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--warmup", type=int, default=32)
    p.add_argument("--stop", type=Path)
    args = vars(p.parse_args())
    stop = args.pop("stop")

    def check():
        if (args["out"] / "STOP").exists() or (stop and stop.exists()):
            raise SystemExit("Stop requested")

    mx.set_cache_limit(550 * 2**20)
    fit(**args, check=check)


if __name__ == "__main__":
    main()
