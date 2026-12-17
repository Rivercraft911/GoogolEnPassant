"""Two independent V30 tests for noise in self-play outcomes."""

import operator

import numpy as np


def centered_log_probability(logits, chosen):
    """Subtract the policy's expected log probability from the sampled one.

    The log normalizer cancels. Supply one finite logit per legal action,
    after applying the temperature used for the actual draw.
    """
    x = np.asarray(logits, dtype=np.float64)
    j = operator.index(chosen)
    if x.ndim != 1 or not 0 <= j < x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite legal logits and a valid sampled action")
    z = x - x.max()
    p = np.exp(z)
    return float(z[j] - np.dot(p, z) / p.sum())


def corrected_outcome(score, later_samples, coefficient):
    """Estimate the score of a forced move from its continuation.

    Each later sample contains legal logits, the sampled index and a sign
    (+1 for the root mover, -1 for its opponent). Skip deterministic turns.
    Never include the action being trained. The coefficient must be fixed on
    separate games. The corrected target may fall outside [0, 1].
    """
    if score not in (0, 0.5, 1) or not np.isfinite(coefficient):
        raise ValueError("Invalid game result or coefficient")
    result = float(score)
    for logits, chosen, sign in later_samples:
        if sign not in (-1, 1):
            raise ValueError("Expected a sign of 1 or -1")
        result -= coefficient * sign * centered_log_probability(logits, chosen)
    return result


def group_advantages(white_scores, sibling_weight):
    """Compare each result with a blend of a draw and the other games' mean.

    Use independent games from the same opening and freeze the weight before
    observing this group. Return White's advantages. Negate for Black.
    """
    y = np.asarray(white_scores, dtype=np.float64)
    if y.ndim != 1 or not y.size or not np.isin(y, (0, 0.5, 1)).all():
        raise ValueError("Expected at least one win, draw or loss")
    if not 0 <= sibling_weight <= 1:
        raise ValueError("Expected a sibling weight between zero and one")
    if y.size == 1:
        return y - 0.5
    others = (y.sum() - y) / (y.size - 1)
    return y - (0.5 + sibling_weight * (others - 0.5))
