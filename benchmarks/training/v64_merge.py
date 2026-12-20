"""Approximate a shorter Book's decay using the longer fit's block displacements."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import v64_endpoints as dev
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.training import rev2, rev2_prefix, v64_scale as scale, v64_series_log as log
from gep.training.scale_core import make_optimizer


DONORS = {10: 30, 30: 60}


def coefficients(steps, warmup, per_block=977):
    """Turn the two scheduled step-size paths into a common weight per checkpoint."""
    start = 3*steps//4
    if steps % 4 or start < 2*warmup or per_block <= 0 or (steps-start) % per_block:
        raise ValueError("Expected a full decay window")
    indices = mx.arange(start, steps, dtype=mx.uint64)
    rates = []
    for group in make_optimizer("muon", steps, warmup).optimizers:
        values = np.asarray(group._schedulers["learning_rate"](indices), dtype=np.float64)
        rates.append(values/values[0])
    if len(rates) != 2 or not np.allclose(*rates, rtol=0, atol=2e-7):
        raise ValueError("The two optimizers use different decay schedules")
    fractions = rates[0].reshape(-1, per_block).mean(1)
    weights = -np.diff(np.r_[1., fractions, 0.])
    if (not np.isfinite(weights).all() or (weights < 0).any()
            or abs(weights.sum()-1) > 1e-12):
        raise ValueError("Invalid averaging weights")
    return weights


def average(states, weights):
    """All keys come from the FP32 inference model. Exclude the optimizer."""
    if (not states or len(states) != len(weights) or not states[0]
            or not np.isfinite(weights).all() or min(weights) < 0 or abs(sum(weights)-1) > 1e-12
            or any(row.keys() != states[0].keys() for row in states)):
        raise ValueError("Different states or invalid weights")
    result = {}
    for name, ref in states[0].items():
        total = np.zeros(ref.shape, np.float64)
        for row, weight in zip(states, weights, strict=True):
            x = row[name]
            if x.shape != ref.shape or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError("Invalid master weights")
            total += x.astype(np.float64)*weight
        result[name] = total.astype(np.float32)
    return result


def restore(path, spec, step):
    trainer = rev2.Trainer("echo", spec["seed"], spec["steps"], "muon", "bf16", spec["warmup"],
                           resume=path, model_factory=partial(rev2.build, "book", "echo"))
    rev2_prefix.restore(trainer, step)
    tensors = {k: np.asarray(x).copy() for k, x in tree_flatten(trainer.params["weights"])}
    if sum(x.size for x in tensors.values()) != scale.WEIGHTS:
        raise ValueError("Unexpected Book parameter count")
    return tensors


def player(folder, tensors, spec, method, study):
    """Publish a separate inference-only artifact. Verify every weight on replay."""
    folder.mkdir(exist_ok=True, parents=True)
    weights, model = folder/"model.safetensors", folder/"model.json"
    if not weights.exists():
        with TemporaryDirectory(dir=folder) as tmp:
            p = Path(tmp)/weights.name
            mx.save_safetensors(str(p), {k: mx.array(x) for k, x in tensors.items()})
            weights.hardlink_to(p)
    config = {k: spec[k] for k in ("inference", "size", "variant", "seed", "passes", "params",
                                   "positions", "steps", "blend", "batch", "precision", "warmup")}
    row = dict(**config, role="development", method=method, study=study, weights_sha256=digest(weights))
    saved = mx.load(str(weights))
    if (weights.is_symlink() or saved.keys() != tensors.keys()
            or any(x.dtype != mx.float32 or not np.array_equal(np.asarray(x), tensors[k])
                   for k, x in saved.items())):
        raise ValueError("Different inference tensors")
    save(model, row)
    rev2.load_model(weights)
    return dev.Fit(weights, row, dict(metadata=digest(model)))


def prepare(work, seed, budget):
    mx.set_default_device(mx.cpu)
    donor = DONORS[budget]
    long, root = log.storage(work, seed, donor)
    short, _ = scale.stages(work/"v64/scale", seed, budget)
    scale.guard(work, root)
    control, source = dev.finished(work, short), dev.finished(work, long)
    dev.cohort(source, [control])
    end = 2*budget
    start = 3*budget//2
    orig, current = (read(d/"progress.json") for d in (short, long))
    spec = orig["spec"]
    for cursor, fit in ((orig, control), (current, source)):
        if (cursor["curve"] != fit.row["curve"] or "completion" not in fit.sources
                or any(fit.row.get(k) != v for k, v in cursor["spec"].items())):
            raise ValueError("Published fit and checkpoint disagree")
    if (control.millions != budget or source.millions != donor or control.seed != seed
            or current["spec"]["share_from"]["positions"] != start*scale.BLOCK
            or current["spec"]["share_from"]["model_sha256"] != control.sources["metadata"]
            or current["spec"]["share_from"]["state_sha256"] != orig["curve"][start-1]["prefix_state_sha256"]
            or current["curve"][:start] != orig["curve"][:start]
            or current["spec"]["prefix_blocks"] < end or rev2_prefix._split(spec) != start):
        raise ValueError("Different pre-decay history")
    rev2_prefix.check_rates(spec["steps"], current["spec"]["steps"], spec["warmup"])
    first = check(short/"prefix.safetensors", current["curve"][start-1]["prefix_state_sha256"])
    then = monotonic()
    states = [restore(first, spec, orig["curve"][start-1])]
    inputs, copy_s, size = [digest(first)], 0., 0
    for block in range(start+1, end+1):
        scale.guard(work, root)
        if not (root/f"block-{block:03d}.json").is_file():
            raise ValueError("Missing stable checkpoint")
        path, retained = log.archive(work, seed, donor, block)
        doc = retained["progress"]
        if doc["spec"] != current["spec"] or doc["curve"] != current["curve"][:block]:
            raise ValueError("Copy is from a different trajectory")
        inputs.append(doc["sha256"])
        copy_s += retained["copy_s"]
        size += path.stat().st_size
        states.append(restore(path, doc["spec"], doc["curve"][-1]))
    ratios = coefficients(spec["steps"], spec["warmup"])
    merged = average(states, ratios)
    trial = dict(script=digest(Path(__file__)), source=source.identity(), control=control.identity(),
                 positions=[i*scale.BLOCK for i in range(start, end+1)], states=inputs,
                 coefficients=ratios.tolist(), copy_s=copy_s, bytes=size, extra_visits=0)
    save(root/"study.json", trial)
    stamp = digest(root/"study.json")
    fits = dict(control=control, merged=player(root/"merged", merged, spec, "linear-blocks", stamp),
                raw=player(root/"raw", states[-1], spec, "last-stable", stamp))
    if len({r.row["weights_sha256"] for r in fits.values()}) != len(fits):
        raise ValueError("Duplicate players")
    cost = root/"cost.json"
    if not cost.is_file():
        save(cost, dict(study=stamp, restore_average_publish_s=monotonic()-then))
    price = read(cost)
    if price["study"] != stamp or not 0 < price["restore_average_publish_s"] < np.inf:
        raise ValueError("Different build or time")
    return fits, dict(**trial, **price)
