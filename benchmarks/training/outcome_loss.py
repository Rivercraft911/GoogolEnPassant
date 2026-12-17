"""Learn mover outcomes from completed games and stay close to a frozen policy."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def validate(batch):
    """Check NumPy replay targets once before passing batches to compiled MLX."""
    legal, action, outcome, prior = (batch[k] for k in ("legal", "action", "outcome", "prior"))
    if legal.ndim != 2 or not legal.size or legal.dtype != np.bool_:
        raise ValueError("Expected a nonempty boolean legal mask [B,M]")
    b, moves = legal.shape
    if action.shape != (b,) or action.dtype != np.int32:
        raise ValueError("Expected int32 action indices [B]")
    if (action < 0).any() or (action >= moves).any() or not legal[np.arange(b), action].all():
        raise ValueError("Played action must be legal")
    if outcome.shape != (b,) or outcome.dtype != np.int32 or not np.isin(outcome, [0, 1, 2]).all():
        raise ValueError("Expected int32 mover outcomes [B] in loss, draw, win order")
    if prior.shape != legal.shape or prior.dtype != np.float32:
        raise ValueError("Expected float32 prior probabilities [B,M]")
    if not np.isfinite(prior).all() or (prior < 0).any() or prior[~legal].any():
        raise ValueError("Expected finite nonnegative prior with zero padding")
    if not np.allclose(prior.sum(axis=1), 1., rtol=1e-5):
        raise ValueError("Prior must sum to one per position")


def _masked(logits, legal):
    if legal.ndim != 2 or legal.dtype != mx.bool_ or logits.shape != legal.shape:
        raise ValueError("Expected policy logits and boolean legal mask [B,M]")
    return mx.where(legal, logits.astype(mx.float32), -mx.inf)


def prior_probs(logits, legal):
    """Freeze the parent's legal policy. Empty rows stay zero for validation."""
    masked = _masked(logits, legal)
    safe = mx.where(legal.any(axis=1, keepdims=True), masked, 0.)
    return mx.stop_gradient(mx.where(legal, mx.softmax(safe, axis=1), 0.))


def loss(model, x, aux, m, legal, history, action, outcome, prior, *, anchor=1.0):
    """Score the played move and board from the mover's perspective."""
    logits, value, wdl = model(x, aux, m, legal, history)
    masked = _masked(logits, legal)
    b = len(legal)
    if prior.shape != legal.shape or wdl.shape != (*legal.shape, 3):
        raise ValueError("Expected prior [B,M] and move outcome logits [B,M,3]")
    if action.shape != (b,) or outcome.shape != (b,) or value.shape != (b,):
        raise ValueError("Expected one action, outcome and board value per position")

    played = wdl[mx.arange(b), action].astype(mx.float32)
    wdl_ce = nn.losses.cross_entropy(played, outcome, reduction="mean")
    value_bce = nn.losses.binary_cross_entropy(value.astype(mx.float32), outcome * .5)

    # Restrict the log ratio to positive prior mass. The normalizer still
    # includes every legal move, even when its parent probability is zero.
    prior = mx.stop_gradient(prior)
    log_prior = mx.log(mx.where(prior > 0, prior, 1.))
    log_policy = mx.where(prior > 0, nn.log_softmax(masked, axis=1), 0.)
    anchor_kl = (prior * (log_prior - log_policy)).sum(axis=1).mean()
    total = wdl_ce + anchor * anchor_kl + .5 * value_bce
    return total, mx.stack([wdl_ce, anchor_kl, value_bce])
