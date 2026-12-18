"""Stateless GPU fit and CPU match entry points. No cloud calls at import time."""
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


MOUNT = Path("/inputs")
CACHE = Path("/tmp/gep-shards")
FP32_ENV = {"MLX_ENABLE_TF32": "0", "NVIDIA_TF32_OVERRIDE": "0"}


def guard(until):
    if not (0 < until - time.time() <= 3605):
        raise TimeoutError("Experiment window closed or invalid")


def verified(inventory, name):
    from benchmarks.evaluation.rev2_matches import digest
    if Path(name).name != name or name not in inventory:
        raise ValueError("Unexpected input")
    path = MOUNT / name
    if path.stat().st_size != inventory[name]["bytes"] or digest(path) != inventory[name]["sha256"]:
        raise ValueError(f"Input changed: {name}")
    return path


def unpack_shard(inventory, root, index, item):
    from benchmarks.evaluation.rev2_matches import digest
    if item["file"] != f"shard{index:02d}.npz":
        raise ValueError("Unexpected training file")
    path = root / item["file"]
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        with gzip.open(verified(inventory, path.name + ".gz"), "rb") as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst, 2**20)
        if digest(tmp) != item["sha256"]:
            raise ValueError("Changed shard after decompression")
        tmp.replace(path)
    # Each trainer or labeler verifies the uncompressed hash again when opening.
    return path


def stage(inventory, count, until, *, label_sha=None, hybrid=False):
    """Decompress only the needed prefix and keep it on the container's local disk."""
    from benchmarks.evaluation.rev2_matches import digest, read
    manifest = verified(inventory, "manifest.json")
    spec = read(manifest)
    if count not in (2, 10, 20) or len(spec["shards"]) < count:
        raise ValueError("Missing training shards")
    root = CACHE / digest(manifest)
    names = ["manifest.json", "dev.npz", "reference.safetensors", "reference.npz"]
    if hybrid:
        names.extend(["book-reference.safetensors", "book-reference.npz", "bt4.onnx", "bt4-reference.npz"])
    if label_sha is not None:
        if hybrid or digest(verified(inventory, "bt4.json")) != label_sha:
            raise ValueError("Wrong teacher manifest")
        root = root / label_sha
        names.append("bt4.json")
        names.extend(f"bt4-{i:02d}.npz" for i in range(count))
    root.mkdir(parents=True, exist_ok=True)
    for name in names:
        guard(until)
        dest = root / name
        if not dest.is_file() or digest(dest) != inventory[name]["sha256"]:
            shutil.copyfile(verified(inventory, name), dest)
    for i, item in enumerate(spec["shards"][:count]):
        guard(until)
        unpack_shard(inventory, root, i, item)
    return root


def artifacts(out, marks):
    def files(folder):
        return {name: (folder / name).read_bytes() for name in ("model.json", "model.safetensors")}
    final = files(out)
    final["predictions.npz"] = (out / "predictions.npz").read_bytes()
    return final, {str(n): files(out / f"at-{n}") for n in marks}


def gpu_device(requested):
    if any(os.getenv(k) != v for k, v in FP32_ENV.items()):
        raise RuntimeError("Require full precision for FP32 matrix products")
    import mlx.core as mx
    if not mx.cuda.is_available() or mx.device_count(mx.gpu) != 1:
        raise RuntimeError("Expected one visible CUDA device")
    mx.set_default_device(mx.gpu)
    device = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        text=True, timeout=10).strip()
    if requested.split("-")[0].rstrip("!") not in device:
        raise RuntimeError(f"Unexpected device {device}")
    return device


def label_shard(job, inventory, until):
    """Return a single compact file. The caller publishes it on the external drive."""
    guard(until)
    started = time.monotonic()
    from benchmarks.data.rev2_bt4 import EXPORTS, Teacher
    from benchmarks.data.rev2_labels import label
    from benchmarks.evaluation.rev2_matches import read
    device = gpu_device(job["gpu"])
    index = job["index"]
    if type(index) is not int or not 0 <= index < 10:
        raise ValueError("Expected a first-stage shard")
    entry = read(verified(inventory, "manifest.json"))["shards"][index]
    teacher = Teacher(verified(inventory, "bt4.onnx"), device="cuda")
    if teacher.sha != job["export"] or EXPORTS[teacher.sha] != "f16":
        raise ValueError("Wrong teacher for the label pass")
    guard(until)
    with tempfile.TemporaryDirectory() as tmp:
        source = unpack_shard(inventory, Path(tmp), index, entry)
        dest = Path(tmp) / f"bt4-{index:02d}.npz"
        meta = label(teacher, source, entry, dest, batch=256, check=lambda: guard(until))
        guard(until)
        return dict(job=job, device=device, meta=meta, blob=dest.read_bytes(),
                    elapsed_s=time.monotonic() - started)


def gpu(job, inventory, until):
    """Require NVIDIA hardware. A different backend invalidates the speed comparison."""
    guard(until)
    started = time.monotonic()
    import mlx.core as mx
    device = gpu_device(job["gpu"])
    from benchmarks.training.rev2_accel import pilot, timed_fit
    count = {1_000_000: 2, 5_000_000: 10, 10_000_000: 20}[job["positions"]]
    inputs = stage(inventory, count, until, label_sha=job.get("labels_sha256"),
                   hybrid=job["stage"] == "hybrid-pilot")
    setup = time.monotonic() - started
    guard(until)
    mx.reset_peak_memory()
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        files, snapshots = {}, {}
        if job["stage"] == "pilot":
            result = pilot(inputs, out, lambda: guard(until))
        elif job["stage"] == "hybrid-pilot":
            from benchmarks.training.rev2_hybrid import pilot as hybrid_pilot
            result = hybrid_pilot(inputs, out, lambda: guard(until))
        else:
            result = timed_fit(inputs, out, job, lambda: guard(until))
            files, snapshots = artifacts(out, job.get("snapshots", ()))
        guard(until)
        return dict(job=job, device=device, mlx=mx.__version__, setup_s=setup, metrics=result,
                    elapsed_s=time.monotonic() - started, files=files, snapshots=snapshots)


def write_player(folder, player):
    folder.mkdir()
    for name in ("model.safetensors", "model.json"):
        (folder / name).write_bytes(player[name])
    return folder / "model.safetensors"


def grade(stage_name, candidate, opponent, inventory, until):
    """Ship small checkpoints to a CPU worker and return the replayable game records."""
    guard(until)
    started = time.monotonic()
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    from benchmarks.evaluation.rev2_matches import run
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        if stage_name == "probe":
            from benchmarks.data.rev2_bundle import REFERENCE
            weights = verified(inventory, "reference.safetensors")
            metadata = dict(inference="rev2", size="blunder", variant="echo", passes=2,
                            params=469142, weights_sha256=REFERENCE)
            candidate = {"model.safetensors": weights.read_bytes(), "model.json": json.dumps(metadata).encode()}
        a = write_player(root / "a", candidate)
        b = (verified(inventory, "l1.safetensors") if opponent is None else
             write_player(root / "b", opponent))
        path = verified(inventory, stage_name + ".json")
        out = root / "games"
        summary = run(a, b, path, out)
        guard(until)
        files = {p.name: p.read_bytes() for p in out.glob("*.json")}
        return dict(elapsed_s=time.monotonic() - started, summary=summary, files=files)
