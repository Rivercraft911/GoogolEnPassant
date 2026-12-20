"""Compare refreshed and stale Book trajectories with matched shuffled outcome controls."""
import argparse
from functools import partial
from pathlib import Path
from time import monotonic

import numpy as np

from benchmarks.data.v64_rl import (MODELS, PARENT, RIVALS, SEED, TEMP, WORK, cpu, exclusions,
                                     get_prefixes, guard, load, output, stamp)
from benchmarks.data.v64_rl_rollouts import collect, records, reference
from benchmarks.evaluation.rev2_matches import read, save

ARMS = ("stale", "stale-shuffled", "online", "online-shuffled")
LR = 5e-6
BATCH = 32
ROUNDS = 4
LIMIT = .1


def shuffled(scores, seed):
    """Derange whole completed games within a rival and learner color."""
    rng = np.random.default_rng(seed)
    source = np.arange(len(scores))
    for j in range(4):
        pos = np.flatnonzero((source % 4 == j) & np.isfinite(scores))
        if len(pos) < 2:
            raise ValueError("Too few games to shuffle")
        order = rng.permutation(pos)
        source[order] = np.roll(order, 1)
    return source


def select(data, n, seed):
    """Uniformly sample without replacement inside each rival/color stratum."""
    if not n or n % BATCH:
        raise ValueError("Expected full training batches")
    positions = np.arange(len(data["game"]))
    rng = np.random.default_rng(seed)
    rows = []
    for j in range(4):
        valid = positions[data["eligible"] & (data["game"] % 4 == j)]
        if len(valid) < n//4:
            raise ValueError("Insufficient eligible turns for the fixed quota")
        rows.append(rng.choice(valid, n//4, replace=False))
    return rng.permutation(np.concatenate(rows)).astype(np.int32)


def objective(z, legal, prior, played, logp, credit):
    import mlx.core as mx
    import mlx.nn as nn
    z = mx.where(legal, z, -1e9)
    old = nn.log_softmax(mx.where(legal, prior, -1e9), axis=-1)
    chosen = mx.take_along_axis(nn.log_softmax(z/TEMP, axis=-1), played[:, None], axis=1)[:, 0]
    ratio = mx.exp(chosen - logp)
    loss = -mx.minimum(ratio*credit, mx.clip(ratio, .8, 1.2)*credit).mean()
    kl = (mx.exp(old)*(old-nn.log_softmax(z, axis=-1))).sum(-1).mean()
    return loss + kl, mx.stack([loss, kl])


def fit(net, data, scores, n, seed, shuffle, check):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from benchmarks.training.rev2_adapt import update
    if mx.default_device() != mx.cpu or any(v.dtype != mx.float32 for _, v in tree_flatten(net.parameters())):
        raise ValueError("Expected FP32 weights on CPU")
    source = shuffled(scores, seed+1) if shuffle else np.arange(len(scores))
    ids = select(data, n, seed)
    task = {k: data[k][ids] for k in ("x", "aux", "m", "legal")}
    targets = scores[source[data["game"][ids]]]
    if not np.isfinite(targets).all():
        raise ValueError("Cannot learn from unfinished games")
    credit = targets.astype(np.float32) - data["baseline"][ids]
    extra = [data["prior"][ids], data["played"][ids],
             np.log(data["prob"][ids]).astype(np.float32), credit]

    def loss(model, x, aux, moves, legal, prior, played, logp, credit):
        logits = model(x, aux, moves, legal)[0]
        return objective(logits, legal, prior, played, logp, credit)

    train = update(net, task, extra, loss, np.arange(n), batch=BATCH, rate=LR, check=check)
    return dict(**train, rows=n, games_used=len(np.unique(data["game"][ids])),
                order=stamp(ids.tolist()), outcomes=stamp(source.tolist()),
                target_mean=float(targets.mean()), rms_credit=float(np.sqrt(np.mean(credit**2))))


def drift(net, probe, check):
    logits, _ = reference(probe, net, check)

    def logprobs(z):
        centered = z.astype(np.float64) - z.max(1, keepdims=True)
        return centered - np.log(np.exp(centered).sum(1, keepdims=True))

    before, after = logprobs(probe["prior"]), logprobs(logits)
    kl = (np.exp(before)*(before-after)).sum(1)
    changed = before.argmax(1) != after.argmax(1)
    return dict(rows=len(changed), kl=float(kl.mean()), changed=int(changed.sum()))


def probe_rows(data):
    ids = select(data, 1024, SEED+600)
    return {k: data[k][ids] for k in ("x", "aux", "m", "legal", "prior")}


def schedule(stats, fit_s, recheck_s, cold_s=0.):
    """Project ten distinct round collections and sixteen updates, reserving 100 min to grade."""
    games = stats["games"]
    if (games != 64 or stats["completed"] < .9*games
            or len(set(stats["results"])-{"nan"}) < 2):
        raise ValueError("Insufficient finished or diverse outcomes")
    smallest = min(stats["by_rival_color"])/(games/4)
    for quota in (24, 16, 8):
        if quota <= .8 * smallest:
            break
    else:
        raise ValueError("Too few nonforced decisions in pilot")
    # Include a second network pass for the six refreshed, non-parent collections.
    generation = stats["play_s"] + stats["replay_and_reference_s"] + recheck_s
    projected = {}
    for size in (1024, 512, 256, 128):
        collect_s = 10 * (size/games) * generation + 6 * (size/games) * stats["replay_and_reference_s"]
        train_s = 16 * (size*quota/1024) * fit_s
        # Extra time for post-update checks, checkpoint reload and CPU contention.
        projected[size] = 1.20 * (collect_s+train_s) + 6000 + cold_s
        if projected[size] <= 6*3600:
            return dict(games_per_round=size, rows_per_game=quota,
                        projected_s={str(k): v for k, v in projected.items()})
    raise ValueError("CPU budget exceeded by smallest design")


def pilot(work, repeat=False):
    cpu(work)
    check = partial(guard, work)
    root = output(work) / "pilot"
    target = root / ("repeat.json" if repeat else "plan.json")
    if target.exists():
        report = read(target)
        if report["pilot"]["histories"] != stamp(read(root / "games-0000.json")["games"]):
            raise ValueError("Pilot histories changed")
        print(report, flush=True)
        return
    models = {name: load(work, name) for name in RIVALS}
    parent = models[PARENT]
    lines, seed = get_prefixes(work)[:32], SEED+1
    t = monotonic()
    games, elapsed = collect(root, parent, models, lines, seed, MODELS[PARENT], check)
    recheck_s = monotonic()-t
    # When freshly played, generation is part of elapsed wall time.
    if recheck_s >= elapsed:
        recheck_s -= elapsed
    data, scores, stats = records(games, seed, parent, parent, exclusions(work), check)
    stats.update(play_s=elapsed, recheck_s=recheck_s, histories=stamp(games))
    model = load(work, PARENT)
    trial = fit(model, data, scores, 1024, SEED+2, False, check)
    trial["drift"] = drift(model, probe_rows(data), check)
    if not trial["drift"]["kl"] <= LIMIT:
        raise ValueError("Unstable pilot")
    cold_s = 0.
    if repeat:
        cold = read(root / "plan.json")
        cold_s = cold["trial"]["train_s"]
        times = ("recheck_s", "replay_and_reference_s")
        if (dict(stats, **{k: cold["pilot"][k] for k in times}) != cold["pilot"]
                or dict(trial, train_s=cold_s) != cold["trial"]):
            raise ValueError("Pilot update did not reproduce exactly")
        stats = cold["pilot"]
    plan = schedule(stats, trial["train_s"], stats["recheck_s"], cold_s)
    report = dict(pilot=stats, trial=trial, schedule=plan)
    if repeat:
        report.update(cold_s=cold_s, cold_schedule=cold["schedule"])
    print(report, flush=True)
    save(target, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--repeat", action="store_true")
    pilot(**vars(parser.parse_args()))
