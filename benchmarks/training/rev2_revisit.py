"""Fork the 5M Blunder state for a second visit to each row. Never modify a confirmation fit."""

import argparse
from functools import partial
import hashlib
from pathlib import Path
from time import monotonic, sleep

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import BLOCK, check
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.models.rev2 import build
from benchmarks.reporting import rev2_gate as gate
from benchmarks.training.rev2 import fingerprint, load_inputs, load_model
from benchmarks.training.rev2_confirm import trainer_lock
from benchmarks.training.scale_screen import evaluate
from gep.training.core import labeled, save_json
from gep.training.scale_core import Trainer, run_steps, save_tensors

HALF = 10
STEP = 977
SEEDS = gate.SEEDS["blunder"]
BLEND = dict(variant="echo", blend=0.8, method="raw", auxiliary="none")
TOTAL = 2 * HALF


def order(seed, i):
    return np.random.default_rng([seed, i]).permutation(BLOCK).astype(np.int32)


def validate_rows(curve, seed):
    for i, point in enumerate(curve):
        if (point["positions"] != (i + 1) * BLOCK or point["step"] != (i + 1) * STEP
                or point["order"] != hashlib.sha256(order(seed, i).tobytes()).hexdigest()):
            raise ValueError("Wrong training order or step count")


def settings(work, spec, seed):
    root = work / "v61"
    seeds, _, shards, dev = gate.inputs(root, spec, "blunder", verify_book=False)
    if (spec["candidate"] != BLEND or spec["backends"]["blunder"]["gpu"] is not None
            or seed not in seeds or gate.locked_teacher(spec, shards)):
        raise ValueError("Only the frozen local 80/20 blend can be revisited")
    return root / "runs/confirm" / f"blunder-candidate-{seed}", shards, dev


def validate_parent(folder, spec, seed, shards, dev, *, complete):
    name = "model.json" if complete else "progress.json"
    progress = read(folder / name)
    meta = progress if complete else progress["spec"]
    if complete:
        gate.check_fit(spec, folder, meta, "blunder", seed, "candidate", shards, dev, {}, complete=True)
        check(folder / "model.safetensors", meta["weights_sha256"])
    else:
        gate.check_record(meta, BLEND, "blunder", seed, shards, dev, teacher={})
    if (meta["mlx"] != mx.__version__ or meta.get("batching") or meta["params"] != 469142
            or meta.get("snapshots") != gate.SNAPSHOTS):
        raise ValueError("Training environment changed")
    curve = progress["curve"]
    validate_rows(curve, seed)
    if len(curve) != (TOTAL if complete else HALF):
        raise ValueError("Expected the exact live midpoint or a complete parent")
    snap = folder / f"at-{BLOCK * HALF}"
    check(snap / "model.json", curve[HALF - 1]["snapshot_sha256"])
    check(snap / "model.safetensors", read(snap / "model.json")["weights_sha256"])
    return progress


def capture(work, root, spec, seed):
    """Copy a single published state while it is still in the two-slot save window."""
    parent, shards, dev = settings(work, spec, seed)
    base = root / str(seed)
    base.mkdir(exist_ok=True, parents=True)
    receipt = base / "midpoint.json"
    state = base / "midpoint.safetensors"
    if not receipt.exists():
        row = validate_parent(parent, spec, seed, shards, dev, complete=False)
        if row["state"] != f"state-{(HALF - 1) % 2}.safetensors":
            raise ValueError("Unexpected optimizer state slot")
        # The trainer rotates files with atomic replacements. Its state can change during the copy.
        data = (parent / row["state"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("The midpoint is no longer available")
        if state.exists():
            check(state, row["sha256"])
        else:
            with state.open("xb") as f:
                f.write(data)
        save(receipt, row)
    saved = read(receipt)
    check(state, saved["sha256"])
    if (saved["spec"]["seed"] != seed or len(saved["curve"]) != HALF
            or saved["spec"]["shards"] != shards or saved["spec"]["dev_sha256"] != dev):
        raise ValueError("Wrong saved branch")
    print(seed, "saved", digest(receipt), flush=True)


def audited(work, root, spec, seed):
    parent, shards, dev = settings(work, spec, seed)
    complete = validate_parent(parent, spec, seed, shards, dev, complete=True)
    base = root / str(seed)
    midpoint = read(base / "midpoint.json")
    state = check(base / "midpoint.safetensors", midpoint["sha256"])
    if (midpoint["curve"] != complete["curve"][:HALF]
            or any(complete[k] != v for k, v in midpoint["spec"].items())):
        raise ValueError("Optimizer checkpoint does not belong to the fresh continuation")
    return parent, state, complete, shards, dev


def replay_spec(meta, base):
    # Record every visit explicitly. The sole source manifest still contains 20 unique shards.
    return dict(meta, shards=meta["shards"][:HALF] * 2, snapshots=[],
                experiment="revisit", unique_rows=HALF * BLOCK, visits_per_row=2,
                midpoint=digest(base / "midpoint.json"))


def restore(seed, state, step):
    model = partial(build, "blunder", "echo")
    t = Trainer("echo", seed, gate.SCHEDULE["steps"], "muon", "bf16", gate.SCHEDULE["warmup"],
                resume=state, model_factory=model)
    if t.step_number != step * STEP or t.size != 469142:
        raise ValueError("Unmatched optimizer step or model size")
    return t


def validate_result(record, expected, original):
    if (any(record[k] != v for k, v in expected.items()) or len(record["curve"]) != TOTAL
            or record["curve"][:HALF] != original["curve"][:HALF]
            or record["dev"] != record["curve"][-1]["dev"]):
        raise ValueError("Wrong continuation or incomplete results")
    validate_rows(record["curve"], record["seed"])


def fit(work, root, spec, seed, guard):
    parent, state, fresh, shards, dev = audited(work, root, spec, seed)
    base = root / str(seed)
    saved = read(base / "midpoint.json")
    meta = replay_spec(saved["spec"], base)
    folder = base / "repeat"
    folder.mkdir(exist_ok=True)
    cursor, final = folder / "progress.json", folder / "model.json"
    weights = folder / "model.safetensors"
    if final.exists():
        record = read(final)
        validate_result(record, meta, fresh)
        check(weights, record["weights_sha256"])
        return
    curve = saved["curve"]
    t = restore(seed, state, HALF)
    snap = load_model(parent / f"at-{BLOCK * HALF}/model.safetensors")
    if fingerprint(t.params["weights"]) != fingerprint(snap.parameters()):
        raise ValueError("Optimizer and original snapshot weights disagree")
    if cursor.exists():
        row = read(cursor)
        if (row["spec"] != meta or not HALF < len(row["curve"]) <= TOTAL
                or row["curve"][:HALF] != curve):
            raise ValueError("Unmatched replay cursor")
        curve = row["curve"]
        validate_rows(curve, seed)
        slot = f"state-{(len(curve) - 1) % 2}.safetensors"
        t = restore(seed, check(folder / slot, row["sha256"]), len(curve))
    panel = check(work / "v59/panel/dev.npz", dev)
    panel_batch = min(meta["batch"], 256)
    inputs = labeled(panel)
    with np.load(panel, allow_pickle=False) as f:
        scores = f["score"]
    for i in range(len(curve), TOTAL):
        guard()
        # Only this source choice differs from the fresh second half of the ordinary trainer.
        part = shards[i - HALF]
        path = check(work / "v61/data" / part["file"], part["sha256"])
        train = load_inputs(path, BLOCK, meta["blend"])
        permutation = order(seed, i)
        ids = mx.array(permutation)
        mx.eval(ids, train)
        start = monotonic()
        losses = run_steps(t, train, ids, meta["batch"], callback=lambda *_: guard())
        elapsed = monotonic() - start
        del ids, train
        if t.step_number != (i + 1) * STEP or len(losses) != STEP:
            raise ValueError("Incorrect update count")
        slot = folder / f"state-{i % 2}.safetensors"
        t.save(slot)
        point = dict(positions=(i + 1) * BLOCK, step=t.step_number, train_s=elapsed,
                     order=hashlib.sha256(permutation.tobytes()).hexdigest(), mean_batch_loss=losses.mean(0).tolist())
        if (i + 1) % 2 == 0:
            probe = build("blunder", "echo")
            probe.update(t.params["weights"])
            point["dev"] = evaluate(probe, inputs, scores, panel_batch)[0]
        curve.append(point)
        save_json(cursor, dict(spec=meta, sha256=digest(slot), curve=curve))
        print(seed, point["positions"], point["step"], round(BLOCK / elapsed), "boards/s", flush=True)
    save_tensors(weights, t.params["weights"])
    clone = build("blunder", "echo")
    clone.load_weights(str(weights), strict=True)
    if fingerprint(clone.parameters()) != fingerprint(t.params["weights"]):
        raise ValueError("Export did not preserve all weights")
    stats, raw = evaluate(clone, inputs, scores, panel_batch)
    predictions = folder / "predictions.npz"
    np.savez(predictions, **raw)
    record = dict(meta, dev=stats, curve=curve, train_s=sum(p["train_s"] for p in curve),
                  predictions_sha256=digest(predictions), weights_sha256=digest(weights))
    validate_result(record, meta, fresh)
    save(final, record)
    print(seed, stats, record["weights_sha256"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--stage", choices=("capture", "fit"), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--wait", action="store_true", help="Follow live optimizer snapshots during capture")
    args = parser.parse_args()
    spec = gate.contract_data(args.contract, args.contract_sha256)
    root = args.work / "v63/revisit" / args.contract_sha256

    def guard():
        if (root / "STOP").exists() or (args.work / "v63/control/STOP").exists():
            raise SystemExit("Stop requested")

    mx.set_cache_limit(550 * 2**20)
    seeds = [args.seed] if args.seed else SEEDS
    guard()
    if args.stage == "capture":
        mx.set_default_device(mx.cpu)
        for seed in seeds:
            if args.wait:
                source, _, _ = settings(args.work, spec, seed)
                path = source / "progress.json"
                print("Awaiting midpoint", seed, flush=True)
                while not (root / str(seed) / "midpoint.json").exists():
                    guard()
                    if path.exists() and len(read(path)["curve"]) >= HALF:
                        break
                    sleep(15)
            capture(args.work, root, spec, seed)
    else:
        if args.wait:
            parser.error("--wait only applies to capture")
        mx.set_default_device(mx.gpu)
        with trainer_lock(args.work):
            for seed in seeds:
                guard()
                fit(args.work, root, spec, seed, guard)
                mx.clear_cache()


if __name__ == "__main__":
    main()
