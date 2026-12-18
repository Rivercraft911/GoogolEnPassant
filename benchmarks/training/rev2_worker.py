"""Stateless GPU fit and CPU match entry points. No cloud calls at import time."""
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


MOUNT = Path("/inputs")
CACHE = Path("/tmp/gep-shards")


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


def stage(inventory, count, until):
    """Decompress only the needed prefix and keep it on the container's local disk."""
    from benchmarks.evaluation.rev2_matches import digest, read
    manifest = verified(inventory, "manifest.json")
    spec = read(manifest)
    if count not in (2, 10) or len(spec["shards"]) < count:
        raise ValueError("Missing training shards")
    root = CACHE / digest(manifest)
    root.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.json", "dev.npz", "reference.safetensors", "reference.npz"):
        dest = root / name
        if not dest.is_file() or digest(dest) != inventory[name]["sha256"]:
            shutil.copyfile(verified(inventory, name), dest)
    for i, item in enumerate(spec["shards"][:count]):
        guard(until)
        if item["file"] != f"shard{i:02d}.npz":
            raise ValueError("Unexpected training file")
        path = root / item["file"]
        # The trainer always verifies the uncompressed digest, including on reuse.
        if path.exists():
            continue
        tmp = path.with_suffix(".tmp")
        with gzip.open(verified(inventory, path.name + ".gz"), "rb") as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst, 2**20)
        if digest(tmp) != item["sha256"]:
            raise ValueError("Changed shard after decompression")
        tmp.replace(path)
    return root


def gpu(job, inventory, until):
    """Require NVIDIA hardware. A different backend invalidates the speed comparison."""
    guard(until)
    started = time.monotonic()
    import mlx.core as mx
    if not mx.cuda.is_available() or mx.device_count(mx.gpu) != 1:
        raise RuntimeError("Expected one visible CUDA device")
    mx.set_default_device(mx.gpu)
    device = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        text=True, timeout=10).strip()
    if job["gpu"].split("-")[0].rstrip("!") not in device:
        raise RuntimeError(f"Unexpected device {device}")
    from benchmarks.training.rev2_accel import pilot, timed_fit
    inputs = stage(inventory, 2 if job["positions"] == 1_000_000 else 10, until)
    setup = time.monotonic() - started
    guard(until)
    mx.reset_peak_memory()
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        if job["stage"] == "pilot":
            result = pilot(inputs, out, lambda: guard(until))
            files = {}
        else:
            result = timed_fit(inputs, out, job, lambda: guard(until))
            files = {name: (out / name).read_bytes() for name in
                     ("model.json", "model.safetensors", "predictions.npz")}
        guard(until)
        return dict(job=job, device=device, mlx=mx.__version__, setup_s=setup, metrics=result,
                    elapsed_s=time.monotonic() - started, files=files)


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
