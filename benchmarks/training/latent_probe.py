"""Optional post-training loss for a two-round DeliberateModel.

Hypothesis: contrasting two continuations from the same board encourages the
workspace to retain move-dependent consequences that a root-only loss misses.

Use two separate copies of the trained checkpoint. Keep teacher fixed. For
each training root, sample two distinct legal nonterminal moves without
replacement. Record their column indices in pair[B,2]. Encode the resulting
boards in the usual side-to-move frame in interleaved order A0,B0,A1,B1,...
Both roots and children are (pieces, aux, moves, legal) tuples. Exclude
promotions and any board families reserved for evaluation at both stages.

    old, difference = targets(teacher, roots, children, pair)
    probe = FutureProbe(student)
    gradient = nn.value_and_grad(probe, loss)
    objective, grads = gradient(probe, roots, pair, old, difference)

Cache targets once. Optimize only probe.trainable_parameters(). Save only
probe.student for play. This module bundles no data or training loop.
"""

import mlx.core as mx
import mlx.nn as nn


def targets(teacher, roots, children, pair):
    """Prepare detached targets offline, before compiling the student step."""
    b = len(roots[0])
    if pair.shape != (b, 2) or len(children[0]) != 2*b:
        raise ValueError("Expected two children per root in pair order")
    legal = roots[3]
    if ((pair < 0) | (pair >= legal.shape[1])).any().item():
        raise ValueError("Pair contains an out-of-range column")
    if (pair[:, 0] == pair[:, 1]).any().item() or not mx.take_along_axis(legal, pair, 1).all().item():
        raise ValueError("Choose distinct legal moves")
    pieces, aux, moves, valid = children
    if not valid.any(axis=1).all().item():
        raise ValueError("Each child must have legal replies")
    old = teacher(*roots)[0]
    logits = teacher(*children)[0]
    prob = mx.softmax(mx.where(valid, logits, -1e9), axis=-1)
    # Use the public feature method for a second, offline-only backbone pass.
    x = teacher.features(pieces, aux)
    rows = mx.arange(2*b)[:, None]
    src, dst = (mx.where(valid, moves[:, :, j], 0) for j in (0, 1))
    tokens = mx.concatenate([x[rows, src], x[rows, dst]], axis=-1)
    expected = (prob[:, None, :] @ tokens).reshape(b, 2, 192)
    difference = expected[:, 0] - expected[:, 1]
    return mx.stop_gradient(old), mx.stop_gradient(difference)


class FutureProbe(nn.Module):
    """A temporary decoder on the student's score matrix rows and columns."""

    def __init__(self, student):
        super().__init__()
        if student.rounds != 2:
            raise ValueError("Use the two-round workspace")
        student.freeze()
        student.workspace.unfreeze()
        self.student = student
        self.decoder = nn.Linear(128, 192, bias=False)

    def __call__(self, roots, pair):
        logits, _, axes = self.student(*roots)
        slices = axes[mx.arange(len(pair))[:, None], pair].reshape(len(pair), 2, 128)
        return logits, self.decoder(slices[:, 0] - slices[:, 1])


def loss(probe, roots, pair, old, difference, weight=0.1):
    """Root KL plus a cosine loss. The coefficient is an untested starting point."""
    logits, prediction = probe(roots, pair)
    old = mx.stop_gradient(old)
    target = mx.stop_gradient(difference)
    drift = (mx.softmax(old, axis=-1) * (nn.log_softmax(old, axis=-1)
                                         - nn.log_softmax(logits, axis=-1))).sum(-1)
    norm = mx.sqrt((prediction**2).sum(-1) + 1e-8) * mx.sqrt((target**2).sum(-1) + 1e-8)
    cosine = (prediction * target).sum(-1) / norm
    return (drift + weight * (1 - cosine)).mean()
