"""Test a Book or Blunder restart using a real block and the 30M schedule. No persistent weights."""

import argparse
from functools import partial
from pathlib import Path
import tempfile

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_matches import digest, save
from benchmarks.models.rev2 import build
from benchmarks.training import rev2, rev2_scale_pair as schedule
from benchmarks.training.rev2_confirm import trainer_lock
from gep.training.scale_core import Trainer, run_steps


def state(trainer):
    return dict(step=trainer.step_number, weights=rev2.fingerprint(trainer.params),
                optimizer=rev2.fingerprint(trainer.opt.state))


def decisions(trainer, data, order):
    args = [x[order] for x in data[:4]]
    logits, value, _ = trainer.model(*args)
    policy, value = np.asarray(logits), np.asarray(value)
    legal = np.asarray(args[3])
    if (not np.isfinite(policy).all() or not np.isfinite(value).all()
            or (policy[~legal] > -1e7).any() or not legal[np.arange(len(order)), policy.argmax(1)].all()):
        raise ValueError("Invalid policy or value after restart")
    return policy, value


def compare(live, restored, data, order, batch, guard):
    """Demand exact state, policy and value before any new updates. Check new losses separately."""
    guard()
    before = state(live)
    if before != state(restored) or before["step"] != 3:
        raise ValueError("Optimizer or weights changed across reload")
    a = decisions(live, data, order[:batch])
    b = decisions(restored, data, order[:batch])
    for left, right in zip(a, b, strict=True):
        np.testing.assert_array_equal(left, right)
    x, y = [run_steps(t, data, order, batch, callback=lambda *_: guard()) for t in (live, restored)]
    if x.shape != (3, 2) or live.step_number != 6 or restored.step_number != 6:
        raise ValueError("Wrong number of updates")
    # Same loss tolerance as the 10M worker. Separate GPU updates need not be bitwise identical.
    np.testing.assert_allclose(x, y, atol=.002, rtol=.002)
    return dict(before=before, checked_boards=batch, exact_policy_and_value=True, final_step=6,
                live_loss=x.tolist(), resumed_loss=y.tolist(), max_loss_error=float(np.max(np.abs(x-y))))


def probe(folder, data, size, seed, guard):
    batch, rows = schedule.BATCH, schedule.BLOCK
    tail = rows % batch
    n = 2 * batch + tail
    if not tail or rows < 2*n or len(data[0]) != rows:
        raise ValueError("Need a full training block with a short final batch")
    steps = schedule.BLOCKS * ((rows + batch - 1) // batch)
    new = partial(Trainer, "echo", seed, steps, "muon", "bf16", 256, model_factory=partial(build, size, "echo"))
    guard()
    order = mx.array(np.random.default_rng([seed, 0]).permutation(rows).astype(np.int32))
    live = new()
    initial = state(live)
    run_steps(live, data, order[:n], batch, callback=lambda *_: guard())
    path = folder / "state.safetensors"
    live.save(path)
    result = compare(live, new(resume=path), data, order[n:2*n], batch, guard)
    if (initial["step"] or result["before"]["weights"] == initial["weights"]
            or result["before"]["optimizer"] == initial["optimizer"]):
        raise ValueError("Missing training update")
    return dict(size=size, params=live.size, seed=seed, blend=.8, steps=steps, warmup=256, batch=batch,
                tail=tail, distinct_rows=2*n, mlx=mx.__version__, **result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "block", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--size", required=True, choices=("book", "blunder"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", choices=("cpu", "gpu"), required=True)
    args = p.parse_args()

    def guard():
        for path in (args.work/"v27/control", args.work/"v63/control", args.out.parent, args.block.parent):
            if (path / "STOP").exists():
                raise SystemExit("Stop requested")

    guard()
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with trainer_lock(args.work), tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        mx.set_default_device(mx.gpu if args.device == "gpu" else mx.cpu)
        mx.set_cache_limit(550 * 2**20)
        data = rev2.load_inputs(check(args.block, args.sha256), schedule.BLOCK, .8)
        result = probe(Path(tmp), data, args.size, args.seed, guard)
        guard()
        info = mx.device_info()
        save(args.out, dict(code=digest(Path(__file__)), trainer=digest(Path(rev2.__file__)),
                            block=args.sha256, device=args.device, hardware=info.get("device_name"), **result))
        print(args.size, args.device, "exact state and predictions, max loss difference", result["max_loss_error"],
              digest(args.out))


if __name__ == "__main__":
    main()
