"""Train one 180M Book schedule from the verified 45M state on the local Mac."""

import argparse
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np

from benchmarks.data import v65_inputs as inputs
from benchmarks.data.rev2_cache import BLOCK, check
from benchmarks.data.v65_inputs import COUNT, OLD, SEED, TARGET
from benchmarks.evaluation import v64_endpoints as dev
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting.rev2_endpoints import finished as check_schedule
from benchmarks.training import rev2, rev2_prefix, rev2_scale_pair, v64_scale as scale
from benchmarks.training.rev2_confirm import trainer_lock


SHARED = 3 * OLD // 4
DECAY = 3 * COUNT // 4
UPDATES = math.ceil(BLOCK / scale.BATCH)
RETAIN = (60, 90, 120, 150, 165)


def output(work):
    return work / "v65" / f"book-{SEED}-180m"


def parent(work):
    """Pin the completed control and its *pre-decay* state independently."""
    folder, _ = scale.stages(work / "v64/scale", SEED, 60)
    control = dev.finished(work, folder)
    inventory = read(check(inputs.RESULTS / "v64-ready.json", inputs.INVENTORY))
    record = read(check(inputs.RESULTS / "v64-laws.json", inventory["results"]))["fits"]["60"]
    request = read(folder / "request.json")
    row = control.row
    if (any(record.get(k) != v for k, v in control.identity().items())
            or request["code"] != scale.trainer_hashes()
            or request["hardware"] != mx.device_info().get("device_name")
            or row["mlx"] != mx.__version__ or row["numpy"] != np.__version__
            or row["prefix_blocks"] != SHARED or row["steps"] != OLD * UPDATES
            or row["curve"][SHARED - 1]["step"] != SHARED * UPDATES
            or (SHARED, DECAY, COUNT, UPDATES) != (90, 270, 360, 977)):
        raise ValueError("Expected the original 60M control, software and hardware")
    progress = read(folder / "progress.json")
    if (any(row.get(k) != v for k, v in progress["spec"].items())
            or row["curve"] != progress["curve"]):
        raise ValueError("Control progress differs from its training record")
    rev2_prefix.validate(folder, progress["spec"], progress["curve"], [])
    rev2_prefix.check_rates(row["steps"], COUNT * UPDATES, scale.WARMUP)
    return control


def split(control):
    boundary = control.row["curve"][SHARED - 1]
    return dict(model_sha256=control.sources["metadata"], state_sha256=boundary["prefix_state_sha256"],
                steps=SHARED * UPDATES, positions=SHARED * BLOCK)


def labels(work, stop, *, verify_files):
    """Reconcile all 360 receipts. Hash the actual input files before optimization."""
    prior, plan = inputs.plan(work)
    cache, folder = work / "v63/scale-cache", work / "v65/inputs"
    done = read(folder / "completed.json")
    if read(check(folder / "request.json", done["request"])) != plan:
        raise ValueError("Input generation differs from the selected run")
    manifest = check(cache / f"manifest{COUNT}.json", done["manifest"])
    audit = read(check(cache / f"verified{COUNT}-metal.json", done["verification"]))
    if (audit["manifest"] != done["manifest"] or audit["device"] != "metal"
            or audit["mlx"] != plan["mlx"]):
        raise ValueError("Audit is for another manifest or device")
    result = inputs.check_extension(prior, read(manifest), audit)
    if any(done.get(k) != v for k, v in result.items()):
        raise ValueError("Input completion differs from the label audit")
    if verify_files:
        rev2_scale_pair.verify_inputs(cache, done["manifest"], scale.INDEX, done["verification"],
                                      "metal", stop, blocks=COUNT)
    return manifest, done


def specification(work, control, done, stop):
    original = read(control.weights.parent / "request.json")
    for name, device in (("cpu_restart", "cpu"), ("restart", "metal")):
        # Only use the proofs from the original control. Never launch a new pilot here.
        check(work / f"v64/scale/restart-{device}-{SEED}.json", original[name])
        if scale.pilot(work, SEED, device, stop) != original[name]:
            raise ValueError("Different restart validation")
    return dict(code=scale.trainer_hashes(), selection=scale.INDEX, audit=done["verification"],
                manifest=done["manifest"], inputs=digest(work / "v65/inputs/completed.json"),
                restart=original["restart"], cpu_restart=original["cpu_restart"], seed=SEED,
                positions=TARGET, device="metal", hardware=original["hardware"],
                script=digest(Path(__file__)), parent=control.sources["metadata"], split=split(control),
                retained_millions=list(RETAIN))


def retain(folder, millions):
    """Copy a published optimizer state before its rotating filename is reused."""
    if millions not in RETAIN:
        raise ValueError("Not a retention point")
    doc = read(folder / "progress.json")
    positions = millions * 1_000_000
    n = positions // BLOCK
    if (doc["spec"]["positions"] != TARGET or doc["spec"]["seed"] != SEED
            or len(doc["curve"]) != n or doc["curve"][-1]["positions"] != positions
            or doc["curve"][-1]["step"] != n * UPDATES or doc["state"] != f"state-{(n-1)%2}.safetensors"):
        raise ValueError("Unexpected training checkpoint")
    dest = folder / "retained" / f"{millions}m"
    dest.mkdir(parents=True, exist_ok=True)
    state = dest / "optimizer.safetensors"
    if not state.exists():
        with TemporaryDirectory(dir=dest) as tmp:
            copy = Path(tmp) / "copy"
            shutil.copyfile(folder / doc["state"], copy)
            state.hardlink_to(check(copy, doc["sha256"]))
    if state.is_symlink():
        raise ValueError("Unexpected checkpoint link")
    check(state, doc["sha256"])
    save(dest / "progress.json", dict(doc, state=state.name))
    return digest(dest / "progress.json")


class Monitor:
    def __init__(self, folder, live):
        self.folder = folder
        self.live = live
        self.marks = {n * 1_000_000: n for n in RETAIN}

    def batch(self, start, n, elapsed):
        self.live.batch(start, n, elapsed)
        if start in self.marks:
            mark = self.marks.pop(start)
            print("Retained", mark, "M", retain(self.folder, mark), flush=True)


def expected(control, manifest):
    spec = read(control.weights.parent / "progress.json")["spec"]
    shards, dev_hash = rev2.select(manifest, TARGET)
    if (shards[:OLD] != spec["shards"] or dev_hash != spec["dev_sha256"]
            or len(shards) != COUNT or any(s["rows"] != BLOCK for s in shards)):
        raise ValueError("Long schedule does not extend the original selection")
    return dict(spec, positions=TARGET, shards=shards, steps=COUNT * UPDATES,
                prefix_blocks=DECAY, share_from=split(control))


def validate_history(row, spec, control):
    curve = row["curve"]
    if (any(row.get(k) != v for k, v in spec.items()) or len(curve) != COUNT
            or curve[:SHARED] != control.row["curve"][:SHARED]
            or curve[SHARED]["tensors_sha256"] == control.row["curve"][SHARED]["tensors_sha256"]
            or curve[-1]["dev"] != row["dev"] or curve[-1]["step"] != COUNT * UPDATES):
        raise ValueError("Unexpected run, inherited history or training endpoint")
    for i, block in enumerate(curve):
        if (block["positions"] != (i+1)*BLOCK or block["step"] != (i+1)*UPDATES
                or not 0 < block["train_s"] < math.inf or len(block["mean_batch_loss"]) != 2
                or not all(math.isfinite(x) for x in block["mean_batch_loss"])
                or ((i == 0 or i % 2 == 1) and "dev" not in block)
                or ("dev" in block and not math.isfinite(block["dev"]["ce"]))):
            raise ValueError(f"Invalid training row at block {i}")
    return dict(new_visits=(COUNT - SHARED) * BLOCK,
                train_s=sum(r["train_s"] for r in curve[SHARED:]), dev=row["dev"])


def validate_state(folder, doc, spec, curve, name):
    state = folder / name
    if (doc["state"] != name or state.is_symlink() or doc["spec"] != spec
            or doc["curve"] != curve or digest(state) != doc["sha256"]):
        raise ValueError("Checkpoint or training history differs from the published state")


def completion(folder, control, spec):
    """Verify every retained state, the complete training curve and the inference export."""
    metadata = folder / "model.json"
    row = read(metadata)
    timing = validate_history(row, spec, control)
    pin = dict(seed=SEED, weights=row["weights_sha256"], metadata=digest(metadata))
    weights = check_schedule(folder, "book", 180, pin, spec["shards"])
    check(folder / "predictions.npz", row["predictions_sha256"])
    curve = row["curve"]
    rev2_prefix.validate(folder, spec, curve, control.row["curve"][:SHARED])
    validate_state(folder, read(folder / "progress.json"), spec, curve, f"state-{(COUNT-1)%2}.safetensors")
    retained = {}
    for mark in RETAIN:
        dest = folder / "retained" / f"{mark}m"
        path = dest / "progress.json"
        validate_state(dest, read(path), spec, curve[:mark * 1_000_000 // BLOCK], "optimizer.safetensors")
        retained[str(mark)] = digest(path)
    receipt = dict(request=digest(folder / "request.json"), model=pin["metadata"], retained=retained, **timing)
    return weights, row, receipt


def finished(work, stop=lambda: None):
    """Open the published long-run student for development games only after verification."""
    folder = output(work)
    done = read(folder / "completed.json")
    stop()
    control = parent(work)
    manifest, info = labels(work, stop, verify_files=False)
    request = specification(work, control, info, stop)
    if read(check(folder / "request.json", done["request"])) != request:
        raise ValueError("Training request no longer matches the run")
    weights, row, receipt = completion(folder, control, expected(control, manifest))
    if done != receipt:
        raise ValueError("Invalid completion receipt")
    sources = dict(metadata=done["model"], manifest=request["manifest"], verification=request["audit"],
                   completion=digest(folder / "completed.json"))
    fit = dev.Fit(weights, row, sources)
    return dev.cohort(fit, [control])


def run(work):
    folder = output(work)
    live = scale.Progress(folder, TARGET, SEED)

    def stop():
        inputs.guard(work, folder)
        if live.last is not None:
            live.publish()

    stop()
    with trainer_lock(work):
        mx.set_default_device(mx.gpu)
        mx.set_cache_limit(550 * 2**20)
        folder.mkdir(parents=True, exist_ok=True)
        live.phase("checking")
        control = parent(work)
        manifest, info = labels(work, stop, verify_files=True)
        request = specification(work, control, info, stop)
        spec = expected(control, manifest)
        save(folder / "request.json", request)
        stop()
        print("Restoring", request["split"], "or latest durable block", flush=True)
        live.phase("training")
        monitor = Monitor(folder, live)
        rev2.fit(manifest, manifest.parent / "dev.npz", folder, size="book", variant="echo",
                 seed=SEED, positions=TARGET, blend=.8, batch=scale.BATCH, warmup=scale.WARMUP,
                 share_plateau=True, share_from=control.weights.parent, check=stop, on_batch=monitor.batch)
        live.phase("saving")
        _, _, done = completion(folder, control, spec)
        save(folder / "completed.json", done)
        live.phase("finished")
        return done


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--execute", action="store_true", help="Train after the complete input audit")
    args = p.parse_args()
    root = args.work.resolve()
    if args.execute:
        print("Completed", run(root), flush=True)
    else:
        inputs.guard(root, output(root))
        print(dict(parent=parent(root).identity(), positions=TARGET, inherited=SHARED * BLOCK,
                   remaining=(COUNT - SHARED) * BLOCK, steps=COUNT * UPDATES, retained=RETAIN,
                   labels_ready=(root / "v65/inputs/completed.json").is_file()))
