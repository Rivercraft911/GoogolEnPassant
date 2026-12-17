"""Train Echo's reply maps on two moves crossed with two opponent replies.

Scores are from the original mover's perspective. The policy still needs
its own target over all legal moves, including moves outside the pair.
"""

import mlx.core as mx
import numpy as np


def reply_targets(points):
    """Return a sign and weight per [move, reply] matrix of expected points.

    Input has shape [boards, 2, 2]. Both replies must be legal after either
    move. Supply zero matrices for replay rows with no such comparison.
    Integer half-per-mille units match the engine's win/draw/loss precision.
    """
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (2, 2):
        raise ValueError("Expected [boards, 2, 2] mover scores")
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Expected finite scores in [0, 1]")
    units = np.rint(2000 * values).astype(np.int32)
    a, b = (units[:, :, 1] - units[:, :, 0]).T
    # The opponent wants the lower score in the original mover's coordinates.
    gap = np.minimum(np.abs(a), np.abs(b))
    weight = (a * b < 0) * np.clip((gap - 50) / 450, 0, 1)
    return np.sign(a).astype(np.float32), weight.astype(np.float32)


def reply_loss(logits, moves, replies, sign, weight, *, soft=False):
    """Mean weighted contrast for the existing reply scores [B, N, 2, 64].

    moves [B, 2] contains legal slot indices. replies [B, 2, 2] holds
    (source, destination) pairs in the original mover's board frame.
    Use zero weight for missing labels. The pilot multiplies this loss by
    0.05 before adding it to the ordinary policy cross-entropy.
    """
    live = weight > 0
    slot = mx.where(live[:, None], moves, 0)
    endpoints = mx.where(live[:, None, None], replies, 0)
    scores = logits[mx.arange(logits.shape[0])[:, None], slot]

    def read(pair):
        return mx.take_along_axis(scores, pair[..., None], axis=-1).squeeze(-1)

    # Remove preferences shared across moves. A simultaneous swap of the
    # two moves and the two replies must preserve the training signal.
    gain = 0.5 * (read(endpoints) - read(endpoints[:, ::-1])).sum((1, 2))
    if soft:
        z = 4 * mx.tanh(gain * 0.25)
        probability = 0.5 + 0.375 * sign * weight
        error = mx.logaddexp(z, mx.zeros_like(z)) - probability * z
    else:
        error = mx.logaddexp(-sign * gain, mx.zeros_like(gain))
    return (weight * error).mean()
