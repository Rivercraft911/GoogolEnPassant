"""Measure a pair of sequential CUDA graph fits including input conversion and FP32 export."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def child(root):
    # Keep Torch's CUDA libraries out of the MLX process.
    import torch
    from benchmarks.training.rev2_torch_train import train

    spec = json.loads((root / "job.json").read_text())

    def check():
        if not 0 < spec["until"] - time.time() <= 600:
            raise TimeoutError("CUDA graph trial expired")

    if (torch.cuda.device_count() != 1 or "B200" not in torch.cuda.get_device_name()
            or torch.__version__.split("+")[0] != "2.9.1"):
        raise RuntimeError("Expected one B200 and the calibrated framework")
    check()
    torch.set_num_threads(1)
    results = dict(torch=torch.__version__, cuda=torch.version.cuda, fits={})
    for seed in spec["seeds"]:
        check()
        row = train(root / str(seed), spec["size"], seed, spec["method"], spec["count"], check)
        results["fits"][str(seed)] = row
        print("Exported", seed, row["steps"], row["update_s"], row["elapsed_s"], flush=True)
    check()
    (root / "record.json").write_text(json.dumps(results, allow_nan=False))


def prepare(root, job, staged, check):
    import mlx.core as mx
    import numpy as np
    from benchmarks.models.rev2 import build
    from benchmarks.training.rev2 import checked, fingerprint, load_inputs, select
    from gep.training.core import labeled

    def store(name, rows):
        mx.eval(rows)
        if len(rows) != 6:
            raise ValueError("Expected the six Echo input arrays")
        np.savez(root / name, *(np.asarray(x) for x in rows))

    shards, dev_sha = select(staged / "manifest.json", job["count"] * 500_000)
    if len(shards) != job["count"] or any(s["rows"] != 500_000 for s in shards):
        raise ValueError("Need complete 500K shards")
    dev = labeled(checked(staged / "dev.npz", dev_sha))
    store("dev-input.npz", dev)
    for i, s in enumerate(shards):
        check()
        path = checked(staged / s["file"], s["sha256"])
        store(f"train-{i:02d}.npz", load_inputs(path, s["rows"], job["blend"]))
    initials = {}
    for seed in job["seeds"]:
        check()
        dst = root / str(seed)
        dst.mkdir()
        for path in root.glob("*.npz"):
            (dst / path.name).hardlink_to(path)
        # The verified development archive may be on a different filesystem.
        (dst / "dev.npz").write_bytes((staged / "dev.npz").read_bytes())
        mx.random.seed(seed)
        model = build(job["size"], "echo")
        model.save_weights(str(dst / f"init-{job['size']}.safetensors"))
        initials[str(seed)] = fingerprint(model.parameters(), common=True)
    return dev, dict(shards=shards, dev_sha256=dev_sha, initials=initials)


def fit_pair(job, inventory, until):
    from benchmarks.training import rev2_worker as worker
    from benchmarks.training.rev2_torch_probe import portability

    def check():
        worker.guard(until)

    check()
    if (job["gpu"] != "B200" or job["size"] != "blunder" or job["count"] != 10
            or job["blend"] != .8 or job["seeds"] != [6351, 6352] or until - time.time() > 600):
        raise ValueError("Unexpected graph trial")
    start = time.monotonic()
    device = worker.gpu_device(job["gpu"])
    staged = worker.stage(inventory, job["count"], until)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dev, inputs = prepare(root, job, staged, check)
        setup = time.monotonic() - start
        check()
        (root / "job.json").write_text(json.dumps(dict(job, until=until)))
        env = dict(os.environ, PYTHONPATH="/opt/gep-torch:" + str(Path(__file__).resolve().parents[2]))
        subprocess.run([sys.executable, "-B", "-u", "-m", "benchmarks.training.rev2_graph_fit", str(root)],
                       cwd=root, env=env, check=True, timeout=max(.1, until - time.time() - 25))
        record = json.loads((root / "record.json").read_text())
        files = {}
        for seed in job["seeds"]:
            check()
            dst = root / str(seed)
            row = record["fits"][str(seed)]
            row.update(portability(dst, job["size"], dev))
            files[str(seed)] = (dst / f"torch-{job['size']}.safetensors").read_bytes()
        check()
        return dict(job=job, device=device, inputs=inputs, setup_s=setup,
                    elapsed_s=time.monotonic() - start, files=files, **record)


if __name__ == "__main__":
    child(Path(sys.argv[1]))
