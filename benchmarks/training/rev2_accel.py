"""Check MLX parity and time real Rev 2 updates before a parallel screen."""
from functools import partial
from statistics import median
from time import monotonic

import mlx.core as mx
import numpy as np

from benchmarks.models.rev2 import SPRINT, build
from benchmarks.training.rev2 import fingerprint, load_inputs, read, checked, fit
from gep.training.core import labeled
from gep.training.scale_core import Trainer, compute_weights, run_steps


MODES = {
    "ordinary": dict(sync_every=8, preorder=False),
    "fewer_waits": dict(sync_every=32, preorder=False),
    "contiguous": dict(sync_every=32, preorder=True),
}


def parity(inputs, size="blunder"):
    """Compare the same nontrivial weights with the Mac at both precisions."""
    if size not in ("blunder", "book"):
        raise ValueError("Unknown pilot size")
    name = "reference" if size == "blunder" else "book-reference"
    model = build(size, "echo")
    model.load_weights(str(inputs / (name + ".safetensors")), strict=True)
    model.eval()
    args = [x[:128] for x in labeled(inputs / "dev.npz")[:4]]
    with np.load(inputs / (name + ".npz")) as f:
        ref = dict(f)
    legal = ref["legal"]
    if legal.shape != (128, 80) or not np.array_equal(legal, np.asarray(args[3])):
        raise ValueError("Legal slots differ from the reference")
    report = {}
    for dtype, limit, max_error, flips in (("fp32", .002, .03, 1), ("bf16", .10, .9, 8)):
        model.update(compute_weights(model.parameters(), dtype))
        logits, value, _ = model(*args)
        logits, value = np.asarray(logits), np.asarray(value)
        if not np.isfinite(logits).all() or not np.isfinite(value).all() or (logits[~legal] > -1e7).any():
            raise ValueError("Invalid masked policy or value")
        policy = np.abs(logits[legal] - ref[dtype][legal])
        values = np.abs(value - ref[dtype + "_value"])
        changed = int((logits.argmax(1) != ref[dtype].argmax(1)).sum())
        report[dtype] = dict(changed=changed, mean_logit=float(policy.mean()), max_logit=float(policy.max()),
                             mean_value=float(values.mean()), max_value=float(values.max()))
        if (changed > flips or max(policy.mean(), values.mean()) > limit
                or max(policy.max(), values.max()) > max_error):
            raise ValueError(f"Failed {dtype} reference check: {report[dtype]}")
    return report


def choose_mode(samples):
    """Require a repeatable speedup before changing the standard batching."""
    if set(samples) != set(MODES) or any(len(v) != 3 or not all(np.isfinite(x) and x > 0 for x in v)
                                         for v in samples.values()):
        raise ValueError("Expected three finite timings for every batching method")
    base = samples["ordinary"]
    candidates = [name for name, times in samples.items() if median(times) <= .95 * median(base)
                  and sum(t < b for t, b in zip(times, base, strict=True)) >= 2]
    return min(candidates, key=lambda k: median(samples[k])) if candidates else "ordinary"


def new(variant, resume=None):
    return Trainer(variant, 6290, 1954, "muon", "bf16", 256, resume=resume,
                   model_factory=partial(build, "blunder", variant))


def check_resume(data, order, folder, check, *, batch=512, tail=288):
    """Cross a partial batch and compare the next updates on both sides of a reload."""
    state = folder / "test.safetensors"
    trainer = new("echo")
    initial = fingerprint(trainer.params["weights"])
    n = 2 * batch + tail
    run_steps(trainer, data, order[:n], batch, callback=lambda *_: check())
    trainer.save(state)
    restored = new("echo", state)
    if (trainer.step_number != 3 or restored.step_number != 3
            or fingerprint(restored.params) != fingerprint(trainer.params)
            or fingerprint(restored.opt.state) != fingerprint(trainer.opt.state)
            or fingerprint(restored.params["weights"]) == initial):
        raise ValueError("Optimizer resume or nonzero update failed")
    ids = order[n:2*n]
    a = run_steps(trainer, data, ids, batch)
    b = run_steps(restored, data, ids, batch, **MODES["contiguous"])
    np.testing.assert_allclose(a, b, atol=.002, rtol=.002)
    if trainer.step_number != 6 or restored.step_number != 6:
        raise ValueError("Unexpected update count")
    return float(np.max(np.abs(a - b)))


def time_updates(inputs, folder, check, *, label_key=None):
    item = read(inputs / "manifest.json")["shards"][0]
    path = checked(inputs / item["file"], item["sha256"])
    data = load_inputs(path, item["rows"], .8, label_key=label_key)
    order = mx.array(np.random.default_rng(6290).permutation(item["rows"]).astype(np.int32))
    mx.eval(data, order)
    resume_error = check_resume(data, order, folder, check)
    trainer = new("echo")
    times = {key: [] for key in MODES}

    def timed(t, ids, mode):
        check()
        start = monotonic()
        run_steps(t, data, ids, 512, callback=lambda *_: check(), **MODES[mode])
        return monotonic() - start

    keys = list(MODES)
    for key in keys:
        timed(trainer, order[:2048], key)
    for i in range(3):
        ids = order[i * 16384:(i + 1) * 16384]
        for key in keys[i:] + keys[:i]:
            times[key].append(timed(trainer, ids, key))
    mode = choose_mode(times)
    variants = {}
    for variant in SPRINT:
        t = new(variant)
        cold = timed(t, order[:1312], mode)
        warm = timed(t, order[1312:1312 + 16 * 512], mode)
        if t.step_number != 19:
            raise ValueError(f"Incomplete {variant} trial")
        variants[variant] = dict(cold_s=cold, seconds_per_update=warm / 16)
    return dict(resume_max_error=resume_error, seconds_32_updates=times, mode=mode, variants=variants)


def timed_fit(inputs, out, job, check, *, label_manifest=None):
    """Include input validation, gathers, both graph shapes, evaluation and checkpoint export."""
    start = monotonic()
    label_sha = job.get("labels_sha256")
    if label_sha is not None and label_manifest is None:
        label_manifest = inputs / "bt4.json"
    record = fit(inputs / "manifest.json", inputs / "dev.npz", out, size=job.get("size", "blunder"),
                 variant=job["variant"], seed=job["seed"], positions=job["positions"],
                 blend=job["blend"], batch=512, warmup=256, check=check,
                 method=job.get("method", "raw"), snapshots=job.get("snapshots", ()),
                 auxiliary=job.get("auxiliary", "none"), label_manifest=label_manifest,
                 labels_sha256=label_sha,
                 cache_inputs=job["positions"] == 1_000_000, **MODES[job["mode"]])
    seconds = monotonic() - start
    check()
    return dict(fit_s=seconds, update_s=record["train_s"], steps=record["steps"],
                positions=record["positions"], size=record["size"], params=record["params"],
                peak_bytes=mx.get_peak_memory(), dev=record["dev"], weights=record["weights_sha256"])


def pilot(inputs, out, check):
    mx.reset_peak_memory()
    ref = parity(inputs)
    check()
    updates = time_updates(inputs, out, check)
    job = dict(variant="echo", seed=6290, positions=1_000_000, blend=.8, mode=updates["mode"])
    report = timed_fit(inputs, out / "fit", job, check)
    if report["steps"] != 1954:
        raise ValueError("Incomplete 1M pilot")
    return dict(parity=ref, **updates, **report)
