"""Run a Torch graph and a matched MLX control. Neither fit leaves the probe."""

from functools import partial
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic, time

import mlx.core as mx
import numpy as np

from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.models.rev2 import build
from benchmarks.training import rev2_worker as worker
from benchmarks.training.rev2 import fingerprint, load_inputs
from benchmarks.training.rev2_accel import MODES, parity, timed_fit
from benchmarks.training.rev2_cuda_probe import stage, telemetry
from benchmarks.training.scale_screen import evaluate
from gep.training.core import labeled
from gep.training.scale_core import Trainer, run_steps


def prepare(root, job, key, source):
    data = load_inputs(source, 500_000, .8, label_key=key)
    dev = labeled(root / "dev.npz")
    mx.eval(data, dev)
    for name, rows in (("train", data), ("dev", dev)):
        np.savez(root / f"{name}-input.npz", *(np.asarray(x) for x in rows))
    for size in job["sizes"]:
        mx.random.seed(job["seed"])
        model = build(size, "echo")
        model.save_weights(str(root / f"init-{size}.safetensors"))
    return data, dev


def baseline(root, data, size, job, check):
    check()
    started = monotonic()
    t = Trainer("echo", job["seed"], 977, warmup=256, model_factory=partial(build, size, "echo"))
    init = fingerprint(t.params["weights"])
    order = np.random.default_rng([job["seed"], 0]).permutation(500_000).astype(np.int32)
    losses = run_steps(t, data, mx.array(order[:3 * 512 + 288]), 512, **MODES[job["mode"]])
    tag = root / ("mlx-" + size)
    setup = monotonic() - started
    del t
    mx.clear_cache()
    mx.reset_peak_memory()
    trial = dict(variant="echo", size=size, seed=job["seed"], positions=500_000, mode=job["mode"],
                 blend=.8, labels_sha256=job["teacher"]["labels_sha256"])
    row = timed_fit(root, tag, trial, check)
    if read(tag / "model.json")["init"] != init:
        raise ValueError("Inconsistent initial weights")
    row.update(initial_losses=losses[:3].tolist(), seed=job["seed"], init=init, setup_s=setup)
    print("MLX training", size, row["update_s"], row["dev"], flush=True)
    return row


def graph(root, job, until):
    # Isolate the optional wheel and its CUDA dependencies from the baseline.
    check = lambda: worker.guard(until)
    check()
    save(root / "torch.json", dict(job, until=until))
    env = dict(os.environ, PYTHONPATH="/opt/gep-torch:" + str(Path(__file__).resolve().parents[2]))
    with telemetry() as sample:
        started = monotonic()
        subprocess.run([sys.executable, "-B", "-u", "-m", "benchmarks.training.rev2_torch_steps", str(root)],
                       cwd=root, env=env, check=True, timeout=max(.1, until - time() - 20))
        stats = sample(started)
    check()
    result = read(root / "torch-result.json")
    if not result["torch"].split("+")[0] == "2.9.1":
        raise ValueError("Uncalibrated Torch")
    return dict(result, telemetry=stats)


def portability(root, size, dev):
    """Check the new trained weights in the original FP32 implementation."""
    original = build(size, "echo")
    original.load_weights(str(root / f"init-{size}.safetensors"), strict=True)
    stamp = fingerprint(original.parameters())
    path = root / f"torch-{size}.safetensors"
    original.load_weights(str(path), strict=True)
    original.eval()
    with np.load(root / "dev.npz") as f:
        stats, _ = evaluate(original, dev, f["score"], 256)
    i, j = [], []
    for start in range(0, len(dev[0]), 256):
        logits, values = original(*(d[start:start + 256] for d in dev[:4]))[:2]
        i.append(np.asarray(logits))
        j.append(np.asarray(values))
    legal = np.asarray(dev[3])
    with np.load(root / f"torch-{size}.npz") as f:
        other, other_values = f["logits"], f["value"]
    logits, values = np.concatenate(i), np.concatenate(j)
    if other.shape != legal.shape or other_values.shape != values.shape or (other[~legal] > -1e7).any():
        raise ValueError("Different shapes or illegal mask")
    policy, value = np.abs(logits[legal] - other[legal]), np.abs(values - other_values)
    parity = dict(mean_logit=float(policy.mean()), max_logit=float(policy.max()),
                  mean_value=float(value.mean()), max_value=float(value.max()),
                  changed=int((logits.argmax(1) != other.argmax(1)).sum()), decisions=len(logits))
    return dict(init=stamp, weights=digest(path), dev=stats, fp32=parity)


def compare(original, graph):
    if (original["steps"] != 977 or original["positions"] != 500_000
            or any(original[k] != graph[k] for k in ("size", "params", "steps", "positions", "seed", "init"))
            or not 0 < original["update_s"] <= original["fit_s"] <= 600
            or not 0 < graph["update_s"] <= graph["elapsed_s"] <= 600):
        raise ValueError("Different training conditions")
    err = np.abs(np.subtract(original["initial_losses"], graph["initial_losses"]))
    if err.shape != (3, 2) or not np.isfinite(err).all():
        raise ValueError("Missing initial losses")
    diff = graph["dev"]["ce"] - original["dev"]["ce"]
    delta = (graph["dev"]["hits"] - original["dev"]["hits"]) / 8192
    export = graph["fp32"]
    identical = (export["decisions"] == 8192 and export["changed"] <= 8
                 and max(export["mean_logit"], export["mean_value"]) <= .002
                 and max(export["max_logit"], export["max_value"]) <= .03)
    speed = original["update_s"] / graph["update_s"]
    return dict(update_speedup=speed, max_initial_loss_error=float(err.max()), ce_delta=diff, hit_delta=delta,
                candidate=bool(identical and err.max() <= .01 and speed >= 1.25 and diff <= .01 and delta >= -.01))


def graph_trial(job, inventory, until):
    started = monotonic()
    check = lambda: worker.guard(until)
    check()
    gpu = worker.gpu_device(job["gpu"])
    result = dict(job=job, device=gpu, mlx=mx.__version__, controls={}, parity={}, comparisons={})
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source, teacher, key = stage(inventory, root)
        if teacher != job["teacher"]:
            raise ValueError("Wrong teacher")
        data, dev = prepare(root, job, key, source)
        result["input_s"] = monotonic() - started
        for size in job["sizes"]:
            result["parity"][size] = parity(root, size)
        if job["repeat"]:
            result["graph"] = graph(root, job, until)
        for size in job["sizes"]:
            result["controls"][size] = baseline(root, data, size, job, check)
        if not job["repeat"]:
            result["graph"] = graph(root, job, until)
        for size, record in result["graph"]["fits"].items():
            check()
            record.update(portability(root, size, dev))
            result["comparisons"][size] = compare(result["controls"][size], record)
    return dict(result, elapsed_s=monotonic() - started)
