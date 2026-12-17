"""Test terminal credit on logged Blunder moves against reply and shuffled controls."""
import argparse
import hashlib
from pathlib import Path
from time import monotonic

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from benchmarks.evaluation.family_eval import load_checkpoint
from benchmarks.selfplay.rev2_pairs import rng, sample
from benchmarks.training.rev2 import checked, fingerprint, read
from benchmarks.training.rev2_adapt import FIELDS, clone, update
from benchmarks.training.rev2_endgames import PARENT
from gep.training.core import digest, save_json


ARMS = ("terminal", "reply", "shuffled")
TEMPERATURE = .65
BATCH, RATE = 128, 1e-5


def advantage(data, values, arm):
    """The unforced actor plays again two plies later unless the game ends first."""
    if arm not in ARMS:
        raise ValueError("Unknown return")
    target = data["shuffled"] if arm == "shuffled" else data["score"]
    if arm == "reply":
        index = data["next"]
        if (index < -1).any() or (index >= len(values)).any():
            raise ValueError("Wrong next-state index")
        live = index >= 0
        if (not np.array_equal(data["branch"][live], data["branch"][index[live]])
                or not np.array_equal(data["ply"][live] + 2, data["ply"][index[live]])):
            raise ValueError("Expected a next state in the same game and seat")
        target = np.where(live, values[np.maximum(0, index)], target)
    if (values.shape != target.shape or not np.isfinite(target).all() or not np.isfinite(values).all()
            or (target < 0).any() or (target > 1).any() or (values < 0).any() or (values > 1).any()):
        raise ValueError("Invalid value or return")
    return (target - values).astype(np.float32)


def objective(logits, legal, prior, played, credit):
    """PPO clipping at sampling temperature, KL at deployment temperature."""
    z, ref = (mx.where(legal, x, -1e9) for x in (logits, prior))
    delta = nn.log_softmax(z / TEMPERATURE, axis=-1) - nn.log_softmax(ref / TEMPERATURE, axis=-1)
    ratio = mx.exp(mx.take_along_axis(delta, played[:, None], axis=1).squeeze(-1))
    policy = -mx.minimum(ratio * credit, mx.clip(ratio, .8, 1.2) * credit).mean()
    logp = nn.log_softmax(ref, axis=-1)
    kl = (mx.exp(logp) * (logp - nn.log_softmax(z, axis=-1))).sum(-1).mean()
    return policy + kl, mx.stack([policy, kl])


def reference(net, data, check):
    n = len(data["x"])
    old = np.empty(data["legal"].shape, np.float32)
    value = np.empty(n, np.float32)
    for i in range(0, n, BATCH):
        check()
        section = slice(i, i+BATCH)
        logits, v, _ = net(*(mx.array(data[k][section]) for k in FIELDS))
        old[section] = np.asarray(logits)
        value[section] = np.asarray(mx.sigmoid(v))
    if not np.isfinite(old).all() or (old[~data["legal"]] > -1e7).any():
        raise ValueError("Bad reference policy")
    return old, value


def audit_actions(data, prior, meta):
    """Reconstruct the sampling stream for each branch and check the played slots."""
    branch, ply, game = (data[k] for k in ("branch", "ply", "game"))
    if ((np.diff(branch) < 0).any() or (ply < 1).any() or (ply >= meta["cap"]).any()
            or ((branch % 2 == 0) & (ply % 2 == 1)).any()):
        raise ValueError("Unexpected branch order, forced action or Book decision")
    boundaries = np.r_[0, np.flatnonzero(np.diff(branch)) + 1, len(branch)]
    draws = np.empty(len(branch))
    for i, j in zip(boundaries[:-1], boundaries[1:], strict=True):
        random = rng(meta["sample_seed"], game[i], 3 + branch[i] % 2).random(meta["cap"] - 1)
        draws[i:j] = random[ply[i:j] - 1]
    changes, distance = 0, 0.
    for i in range(0, len(draws), 4096):
        section = slice(i, i + 4096)
        z = np.where(data["legal"][section], prior[section], -np.inf).astype(np.float64)
        u = draws[section]
        actual = data["played"][section]
        different = sample(z, u, TEMPERATURE) != actual
        if not different.any():
            continue
        # A different CPU batch shape can move the final floating point bits.
        # Reject any recorded move whose sampling interval is further away.
        z = z[different]
        cdf = np.exp((z - z.max(1, keepdims=True)) / TEMPERATURE).cumsum(1)
        cdf = np.pad(cdf / cdf[:, -1:], ((0, 0), (1, 0)))
        rows = np.arange(len(cdf))
        k = actual[different]
        error = np.maximum(cdf[rows, k] - u[different], u[different] - cdf[rows, k + 1])
        changes += len(error)
        distance = max(distance, float(error.max()))
    if distance > 1e-5:
        raise ValueError(f"Incorrect sampling stream or action with CDF error {distance}")
    return dict(actions=len(draws), mismatches=changes, max_distance=distance)


def train(net, data, old, values, order, arm, check):
    def loss(model, x, aux, m, legal, prior, played, credit):
        return objective(model(x, aux, m, legal)[0], legal, prior, played, credit)

    credit = advantage(data, values, arm)
    extra = [old, data["played"].astype(np.int32), credit]
    return update(net, data, extra, loss, order, batch=BATCH, rate=RATE, check=check)


def run(parent, data, out, seeds, device, check):
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct nonnegative seeds")
    check()
    _, base = load_checkpoint(checked(parent, PARENT), expected="echo")
    meta = read(data / "manifest.json")
    if (meta["actor_sha256"] != PARENT or meta["temperature"] != TEMPERATURE
            or meta["rivals"] != ["book", "blunder"]):
        raise ValueError("Different sampling policy")
    with np.load(checked(data / "steps.npz", meta["steps_sha256"])) as z:
        samples = dict(z)
    for k in ("x", "aux", "m"):
        samples[k] = samples[k].astype(np.int32, copy=False)
    n = len(samples["x"])
    played = samples["played"]
    if (not n or meta["rows"] != n or played.shape != (n,) or (played < 0).any()
            or (played >= samples["legal"].shape[1]).any()
            or not samples["legal"][np.arange(n), played].all()):
        raise ValueError("Invalid logged actions")
    out.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    old, values = reference(clone(parent), samples, check)
    elapsed = monotonic() - start
    audit = audit_actions(samples, old, meta)
    print("Frozen reference", n, elapsed, audit, flush=True)
    for j, seed in enumerate(seeds):
        order = np.random.default_rng(seed).permutation(n).astype(np.int32)
        for arm in ARMS if j % 2 == 0 else ARMS[::-1]:
            check()
            dest = out / f"blunder-{arm}-{seed}"
            dest.mkdir(exist_ok=True)
            path = dest / "model.safetensors"
            marker = path.with_suffix(".json")
            spec = dict(inference="rev2", size="blunder", variant="echo", passes=2,
                        params=base["params"], parent=base, positions=n, arm=arm, seed=seed,
                        batch=BATCH, rate=RATE, temperature=TEMPERATURE, precision="fp32",
                        optimizer="adam", device=device, mlx=mx.__version__, script=digest(__file__),
                        train_sha256=meta["steps_sha256"], audit=audit,
                        order=hashlib.sha256(order.tobytes()).hexdigest())
            if marker.exists():
                row = read(marker)
                if any(row.get(k) != v for k, v in spec.items()):
                    raise ValueError("Different return experiment")
                checked(path, row["weights_sha256"])
                continue
            net = clone(checked(parent, PARENT))
            print("Training", dest, flush=True)
            info = train(net, samples, old, values, order, arm, check)
            net.save_weights(str(path))
            if fingerprint(clone(path).parameters()) != fingerprint(net.parameters()):
                raise ValueError("Checkpoint changed on reload")
            save_json(marker, dict(**spec, **info, prior_s=elapsed, weights_sha256=digest(path)))
            print(dest, info, flush=True)
            mx.clear_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "data", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    p.add_argument("--seeds", nargs="+", type=int, default=[6161, 6162])
    p.add_argument("--stop", type=Path, action="append", default=[])
    args = vars(p.parse_args())
    stops = [args["out"] / "STOP", *args.pop("stop")]

    def check():
        if any(p.exists() for p in stops):
            raise SystemExit("Stop requested")

    mx.set_default_device(mx.cpu if args["device"] == "cpu" else mx.gpu)
    mx.set_cache_limit(550 * 2**20)
    run(**args, check=check)


if __name__ == "__main__":
    main()
