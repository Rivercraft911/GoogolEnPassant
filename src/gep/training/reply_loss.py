"""Use two existing square maps to recover the association of replies to moves."""

import mlx.core as mx


def contrast(axes, pair, replies):
    """axes [B,M,2,64], pair [B,2], replies [B,R,2] in root coordinates.

    Each row of replies is the intersection of both children's legal moves.
    Pad with zero indices and assign the padding zero target mass.
    """
    if axes.ndim != 4 or axes.shape[2:] != (2, 64) or pair.shape != (len(axes), 2):
        raise ValueError("Expected two candidate indices and two 64-square maps per move")
    if replies.ndim != 3 or replies.shape[0] != len(axes) or replies.shape[-1] != 2:
        raise ValueError("Expected a pair of square indices per shared reply")
    selected = axes[mx.arange(len(axes))[:, None], pair]
    diff = selected[:, 0] - selected[:, 1]
    src = mx.take_along_axis(diff[:, 0], replies[..., 0], axis=1)
    dst = mx.take_along_axis(diff[:, 1], replies[..., 1], axis=1)
    return src + dst


def expected_swap_loss(d, target):
    """One loss per root. target[B,2,R] has unit mass per branch.

    Average softplus(swapped score minus matched score) over independent
    samples from the two frozen peer policies. A root-only scorer scores
    log(2), regardless of which board features it uses. No learned decoder.
    """
    if d.ndim != 2 or target.shape != (len(d), 2, d.shape[1]) or d.shape[1] < 2:
        raise ValueError("Expected two peer distributions over at least two reply slots")
    target = mx.stop_gradient(target)
    gap = d[:, None, :] - d[:, :, None]
    weight = target[:, 0, :, None] * target[:, 1, None, :]
    return (weight * mx.logaddexp(0., gap)).sum(axis=(1, 2))


def objective(logits, axes, pair, replies, target, anchor, weight=.1):
    """Imitate the original root policy while preserving reply information.

    Use a frozen peer, two distinct legal candidates and the same finite
    padding sentinel on both legal policy matrices. Each peer distribution
    is renormalized over the common legal replies for that root.
    """
    if logits.ndim != 2 or logits.shape != anchor.shape or logits.shape != axes.shape[:2]:
        raise ValueError("Expected matching legal policy matrices")
    anchor = mx.stop_gradient(anchor)
    kl = mx.logsumexp(logits, axis=1) - mx.logsumexp(anchor, axis=1)
    kl += (mx.softmax(anchor, axis=1) * (anchor - logits)).sum(axis=1)
    match = expected_swap_loss(contrast(axes, pair, replies), target)
    return (kl + weight * match).mean()
