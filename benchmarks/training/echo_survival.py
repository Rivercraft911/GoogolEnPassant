"""NumPy policy targets for the Echo survival benchmark.

All probabilities are in the student's original legal-slot order. Call
survival_targets on the full training set before shuffling into batches.
The training loss is the mean of weight times cross-entropy per board.
"""

import numpy as np


def _policy(values, name):
    p = np.asarray(values)
    if p.ndim != 2 or p.shape[1] != 80 or not len(p) or p.dtype.kind not in "fiu":
        raise ValueError(f"{name} must have shape [N,80] with N positive")
    if (not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            or not np.allclose(p.sum(1), 1, atol=2e-5, rtol=0)):
        raise ValueError(f"{name} must contain normalized probabilities")
    return p


def repair_target(prior, slot, score):
    """Redistribute probability among the scored proposals only.

    prior is a normalized [N,80] policy. slot and score have shape [N,9].
    Each scored proposal needs a distinct legal slot and a mover-relative
    expected score in [0,1]. Use -1 for padding in both arrays.
    """
    p = _policy(prior, "prior")
    j, u = np.asarray(slot), np.asarray(score)
    if j.shape != (len(p), 9) or u.shape != j.shape:
        raise ValueError("Expected [N,9] slots and scores")
    if j.dtype.kind not in "iu" or (j < -1).any() or (j >= 80).any():
        raise ValueError("Legal slots must be integers in [0,79] or -1")
    valid = j >= 0
    if (u.dtype.kind not in "fiu" or not np.isfinite(u).all()
            or np.where(valid, (u < 0) | (u > 1), u != -1).any()):
        raise ValueError("Expected scores in [0,1] with matching -1 padding")
    ordered = np.sort(j, axis=1)
    if ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any():
        raise ValueError("Duplicate scored legal slot")

    out = p.astype(np.float32, copy=True)
    for start in range(0, len(p), 8192):
        block = slice(start, start + 8192)
        ids, ok, s = j[block], valid[block], u[block].astype(np.float64)
        x = np.take_along_axis(p[block], np.maximum(ids, 0), axis=1).astype(np.float64)
        regret = s.max(axis=1, keepdims=True) - s
        # Allow 0.02 expected points of noise. Larger mistakes surrender
        # up to 95% of the probability the student assigned to that move.
        fraction = -0.95 * np.expm1(-np.maximum(regret - 0.02, 0) / 0.035)
        removed = np.where(ok, x * fraction, 0)
        # Share the removed mass among near-best moves, including low priors.
        weight = ok * np.sqrt(x + 1e-6) * np.maximum(1 - regret / 0.02, 0)
        total = weight.sum(axis=1, keepdims=True)
        receive = weight / np.where(total > 0, total, 1) * removed.sum(axis=1, keepdims=True)
        rows, cols = np.nonzero(ok)
        out[start + rows, ids[rows, cols]] = (x - removed + receive)[rows, cols]
    return out


def survival_targets(prior, archive, slot, score):
    """Return float32 policy targets [N,80] and mean-one board weights [N].

    archive is an already normalized [N,80] policy. Each board needs at least
    two scored legal moves. Replay anchors every board. The correction receives
    extra weight when one move leads clearly and its prior probability is low.
    """
    p, j, s = map(np.asarray, (prior, slot, score))
    repaired = repair_target(p, j, s)
    archived = _policy(archive, "archive")
    if archived.shape != p.shape or ((j >= 0).sum(1) < 2).any():
        raise ValueError("Expected matching archive rows and at least two scored moves per board")

    top = np.sort(s, axis=1)[:, -2:]
    gap = top[:, 1] - top[:, 0]
    strength = np.clip((gap - 0.025) / 0.25, 0., 1.)
    best = np.take_along_axis(j, s.argmax(1)[:, None], axis=1)
    mass = np.take_along_axis(p, best, axis=1)[:, 0]
    weight = 1. + 5. * strength * (1. - mass)
    focus = weight - 1.
    replay = 0.75 * p + 0.25 * archived
    target = (focus[:, None] * repaired + replay) / (1. + focus[:, None])
    weight /= weight.mean()
    return target.astype(np.float32, copy=False), weight.astype(np.float32, copy=False)
