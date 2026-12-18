"""Train Echo to estimate the score lost by each move with an archive comparison."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from benchmarks.models.rev2 import SPRINT, build
from gep.training.scale_core import policy_terms


ARMS = ("none", "regret", "regret_shuffled")
WEIGHT = .25
HEAD = "training_regret"


def attach(size, variant):
    if variant not in SPRINT:
        raise ValueError("Regret requires a two-pass sprint model")
    model = build(size, variant)
    # Retain the backbone's names for initialization, Muon and BF16 dispatch.
    model.training_regret = nn.Linear(32, 1)
    model.training_regret.weight = mx.zeros((1, 32))
    model.training_regret.bias = mx.array([-2.])
    return model


def inference(weights):
    return {key: value for key, value in weights.items() if key != HEAD}


def targets(scores, *, shuffle, seed):
    """Use -1 for unknown slots and for boards with fewer than two scored moves.

    Keep tied evaluations. In the control, permute only the scored entries on
    the same board. No information about which legal moves were scored changes.
    """
    if (scores.ndim != 2 or scores.dtype != np.float32 or not scores.shape[1]
            or not np.isfinite(scores).all() or (scores > 1).any()
            or ((scores < 0) & (scores != -1)).any()):
        raise ValueError("Invalid archive scores")
    rng = np.random.default_rng(seed)
    result = np.full_like(scores, -1)
    for start in range(0, len(scores), 8192):
        block = slice(start, start + 8192)
        values = scores[block]
        known = values >= 0
        keep = known & (known.sum(1, keepdims=True) >= 2)
        gap = values.max(1, keepdims=True) - values
        if shuffle:
            # Sort only the observed slot indices, within one row at a time.
            row, col = np.nonzero(keep)
            order = np.lexsort((rng.random(len(row)), row))
            result[block][row, col] = gap[row, col[order]]
        else:
            result[block][keep] = gap[keep]
    return result


def masked_loss(logits, gap, legal):
    """One vote per eligible board. Empty batches add exactly zero gradient."""
    known = legal & (gap >= 0)
    count = known.sum(axis=1)
    bce = nn.losses.binary_cross_entropy(
        logits, mx.where(known, gap, 0.), with_logits=True, reduction="none")
    mean = mx.where(known, bce, 0.).sum(axis=1) / mx.maximum(1, count)
    return mx.where(count >= 2, mean, 0.).sum() / mx.maximum(1, (count >= 2).sum())


def objective(model, pieces, aux, moves, legal, policy, value, gap):
    logits, v, _, hidden = model(pieces, aux, moves, legal, with_hidden=True)
    main, losses = policy_terms(logits, logits, v, policy, value)
    regret = masked_loss(model.training_regret(hidden).squeeze(-1), gap, legal)
    return main + WEIGHT * regret, mx.concatenate([losses, regret[None]])
