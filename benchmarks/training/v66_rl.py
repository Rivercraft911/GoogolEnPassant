"""Depth-matched PPO updates for Book. The reference player always uses two passes."""
from time import monotonic

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from benchmarks.data.v64_rl import stamp
from benchmarks.data.v66_rollouts import ARMS
from benchmarks.training.rev2_adapt import FIELDS
from benchmarks.training.v64_rl import BATCH, LR, ROUNDS, objective

GRADE_RESERVE = 7200
SIZES = (1024, 512, 256, 128)
QUOTAS = (24, 16, 8)


def strata(template):
    """Each game index mod 4 identifies the opponent and the learner color."""
    for d in np.unique(template):
        for seat in range(4):
            games = np.flatnonzero((template == d) & (np.arange(len(template)) % 4 == seat))
            if not len(games):
                raise ValueError("Empty opponent and color stratum")
            yield int(d), games


def shuffle_outcomes(scores, template, seed):
    """Move each complete game to a different game within its depth, seat and rival."""
    rng = np.random.default_rng(seed)
    source = np.arange(len(scores))
    for _, games in strata(template):
        order = rng.permutation(games[np.isfinite(scores[games])])
        if len(order) < 2:
            raise ValueError("Too few complete outcomes to shuffle")
        source[order] = np.roll(order, 1)
    return source


def eligible_per_game(data, template):
    counts = np.bincount(data["game"][data["eligible"]], minlength=len(template))
    return [float(counts[ids].mean()) for d, ids in strata(template)]


def quota(minimum):
    for n in QUOTAS:
        if n <= .8*minimum:
            return n
    raise ValueError("Insufficient eligible actions for the pilot")


def select(data, template, n, seed):
    """Match all arms using the same depth assignment, even for the two-pass control."""
    rng = np.random.default_rng(seed)
    by_depth = {}
    for d, games in strata(template):
        eligible = np.flatnonzero(data["eligible"] & np.isin(data["game"], games))
        target = n * len(games)
        if len(eligible) < target:
            raise ValueError("Insufficient eligible turns for the matched quota")
        by_depth.setdefault(d, []).append(rng.choice(eligible, target, replace=False))
    blocks = []
    for chunks in by_depth.values():
        rows = rng.permutation(np.concatenate(chunks))
        blocks.extend(rows.reshape(-1, BATCH))
    plan = np.random.default_rng([seed, 91]).permutation(np.array(blocks, np.int32))
    if plan.size != len(template)*n or len(np.unique(plan)) != plan.size:
        raise ValueError("Invalid decision schedule")
    return plan


def targets(data, scores, source):
    game = data["game"]
    points = scores[source[game]]
    if not np.isfinite(points).all():
        raise ValueError("Cannot train on unfinished games")
    return points.astype(np.float32) - data["baseline"]


def _step(net, optimizer, state, depth, compiled):
    """One compiled closure per depth. All closures share parameters and Adam moments."""
    def loss(model, x, aux, moves, legal, prior, played, logp, credit):
        if model.passes != depth:
            raise ValueError("Gradient and sampling depths differ")
        return objective(model(x, aux, moves, legal)[0], legal, prior, played, logp, credit)
    grad = nn.value_and_grad(net, loss)

    def step(*args):
        (_, metrics), grads = grad(net, *args)
        optimizer.update(net, grads)
        return metrics
    return mx.compile(step, inputs=state, outputs=state) if compiled else step


def update(net, data, credit, depths, check, *, compiled=True):
    """Shuffle whole depth-homogeneous batches. Reset Adam only between rounds."""
    if (mx.default_device() != mx.cpu or net.passes != 2
            or any(v.dtype != mx.float32 for _, v in tree_flatten(net.parameters()))):
        raise ValueError("Expected an FP32 CPU player at the two-pass default")
    if len(credit) != len(depths)*BATCH or not len(depths):
        raise ValueError("Incomplete gradient batches")
    net.train()
    optimizer = optim.Adam(learning_rate=LR)
    optimizer.init(net.trainable_parameters())
    state = [net.state, optimizer.state]
    steps = {d: _step(net, optimizer, state, d, compiled) for d in set(depths)}
    fields = [data[k] for k in FIELDS] + [data["prior"], data["played"],
                                         np.log(data["prob"]).astype(np.float32), credit]
    started = monotonic()
    stats = []
    try:
        for i, d in enumerate(depths):
            check()
            net.passes = int(d)
            ids = slice(i*BATCH, (i+1)*BATCH)
            metrics = steps[d](*(mx.array(x[ids]) for x in fields))
            mx.eval(metrics, state)
            stats.append(np.asarray(metrics).copy())
            if not np.isfinite(stats[-1]).all():
                raise FloatingPointError("Nonfinite update")
            if (i+1) % 128 == 0:
                print("  steps", i+1, "/", len(depths), round(monotonic()-started, 1), "s", flush=True)
    finally:
        net.passes = 2
        net.eval()
    if (optimizer.state["step"].item() != len(depths)
            or not all(np.isfinite(np.asarray(v)).all() for _, v in tree_flatten(net.parameters()))):
        raise ValueError("Invalid optimizer state or parameters")
    return dict(train_s=monotonic()-started, steps=len(depths),
                mean_losses=np.mean(stats, axis=0, dtype=np.float64).tolist(),
                pass_decisions=int(sum(depths)*BATCH))


def fit(net, data, scores, template, depths, n, seed, placebo, check):
    source = shuffle_outcomes(scores, depths, seed+1) if placebo else np.arange(len(scores))
    rows = select(data, template, n, seed)
    d = depths[data["game"][rows]]
    if not (d == d[:, :1]).all():
        raise ValueError("Mixed-depth gradient batch")
    selected = {k: v[rows.ravel()] for k, v in data.items()}
    credit = targets(selected, scores, source)
    result = update(net, selected, credit, d[:, 0].tolist(), check)
    ledger = dict(order=rows.ravel().tolist(), source=source.tolist(), passes=d[:, 0].tolist())
    result.update(rows=rows.size, selection=stamp(ledger), games_used=len(np.unique(selected["game"])),
                  rms_credit=float(np.sqrt(np.mean(credit**2))),
                  reward_mean=float(scores[source[selected["game"]]].mean()))
    return result, ledger


def schedule(pilot, remaining):
    """Allow 20% overhead on four rounds and keep two hours for all evaluations."""
    if set(pilot) != set(ARMS) or any(r["games"] != 64 or r["completed"] < .9*64
                                      for r in pilot.values()):
        raise ValueError("Need three completed timing trials")
    n = quota(min(min(r["eligible_per_game"]) for r in pilot.values()))
    # Even charge the duplicated first-round streams and per-arm drift probes.
    cost = sum(r["play_s"] + r["replay_s"] + r["reference_s"] + r["drift_s"]
               + r["train_s"]*(64*n/r["rows"]) for r in pilot.values())
    projections = {str(size): 1.2*ROUNDS*cost*size/64 + GRADE_RESERVE for size in SIZES}
    for size in SIZES:
        if projections[str(size)] <= remaining:
            return dict(games=size, quota=n, remaining_s=remaining, projected_s=projections,
                        grading_reserve_s=GRADE_RESERVE)
    raise ValueError("Insufficient time even for 128 games per arm per round")
