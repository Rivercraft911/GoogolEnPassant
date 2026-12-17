"""Echo 2 experiment. Compare each move with all legal alternatives in one pass."""

import mlx.core as mx

from gep.models.echo import EchoModel


def compare_moves(hidden, logits, legal, pair, pool):
    """Average antisymmetric margins without materializing the move-by-move matrix.

    Split the judge features into a and b. The margin of i over j is
    (a_i @ pair @ b_j - a_j @ pair @ b_i) / sqrt(32). Linearity lets us
    replace j with its weighted average. Each move ties itself by construction.
    """
    if pool == "policy":
        # Only the weighting distribution is detached. Both sides of the
        # comparison still teach the judge and the board representation.
        scores = mx.stop_gradient(logits)
    elif pool == "uniform":
        scores = mx.zeros_like(logits)
    else:
        raise ValueError("Expected policy or uniform pooling")

    count = legal.sum(axis=-1, keepdims=True)
    scores = mx.where(legal, scores, -mx.inf)
    # Keep a completely padded row finite, including in the backward pass.
    weights = mx.softmax(mx.where(count > 0, scores, 0.0), axis=-1)
    features = mx.where(legal[..., None], hidden, 0.0)
    pooled = (weights[:, None, :] @ features).squeeze(1)
    a, b = mx.split(pooled, 2, axis=-1)
    direction = mx.concatenate([b @ pair.T, -(a @ pair)], axis=-1)
    correction = (features * direction[:, None, :]).sum(-1) * (32 ** -0.5)
    return mx.where(legal & (count > 1), correction, 0.0)


class _Readout:
    """Expose the judge activations for one call without changing the parent."""

    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    def delta(self, hidden):
        self.hidden = hidden
        return self.model.delta(hidden)


class Echo2(EchoModel):
    """Start exactly at Echo and train a 256-weight comparison alongside it."""

    def __init__(self, pool="policy"):
        if pool not in ("policy", "uniform"):
            raise ValueError("Expected policy or uniform pooling")
        super().__init__()
        self.pool = pool
        self.pair = mx.zeros((16, 16))

    def __call__(self, pieces, aux, moves, legal, refine=True):
        if not refine:
            return super().__call__(pieces, aux, moves, legal, refine=False)
        view = _Readout(self)
        logits, value, reply = EchoModel.__call__(view, pieces, aux, moves, legal)
        adjustment = compare_moves(view.hidden, logits, legal, self.pair, self.pool)
        return logits + adjustment, value, reply
