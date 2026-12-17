"""Echo 3 carries a small state for each candidate across both board passes."""

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map

from gep.models.backbone import David
from gep.models.echo import EchoModel


class _MoveReadout:
    """Observe each pass and the final judge without storing a batch on Echo."""

    def __init__(self, model, moves, history):
        self.model = model
        self.rows = mx.arange(moves.shape[0])[:, None]
        self.start, self.end = moves[..., 0], moves[..., 1]
        # Chess promotion codes 0, 2, 3, 4, 5 map to five embedding rows.
        promotion = mx.maximum(moves[..., 2] - 1, 0)
        self.context = model.promotion(promotion) + model.history(history)[:, None]
        self.state = self.context
        # David traverses this list twice. The observer leaves the board alone.
        self.blocks = [*model.blocks, self.observe]

    def __getattr__(self, name):
        return getattr(self.model, name)

    def features(self, pieces, aux):
        return David.features(self, pieces, aux)

    def observe(self, x, templates):
        board = self.norm(x)
        start = self.pq(board[self.rows, self.start])
        end = self.pk(board[self.rows, self.end])
        prior = self.state if self.recurrent else self.context
        inputs = mx.concatenate([start, end, prior], axis=-1)
        self.state = self.context + mx.tanh(self.transition(inputs))
        return x

    def delta(self, hidden):
        self.judgment = hidden
        return self.model.delta(hidden)


class Echo3(EchoModel):
    """Predict loss, draw and win from the mover's perspective for every move."""

    def __init__(self, *, recurrent=True):
        super().__init__()
        self.recurrent = recurrent
        self.promotion = nn.Embedding(5, 16)
        self.history = nn.Linear(2, 16, bias=False)
        self.transition = nn.Linear(32 + 32 + 16, 16)
        self.wdl = nn.Linear(16 + 32 + 1, 3)
        # The policy initially sees a zero adjustment. A WDL update immediately
        # changes the log odds of winning relative to losing.
        self.wdl.weight = mx.zeros_like(self.wdl.weight)
        self.wdl.bias = mx.zeros_like(self.wdl.bias)

    @classmethod
    def from_echo(cls, parent, *, recurrent=True):
        if (type(parent) is not EchoModel or parent.passes != 2
                or parent.rounds != 2 or not parent.use_slots):
            raise ValueError("Expected a two-pass, two-read EchoModel with slots")
        result = cls(recurrent=recurrent)
        result.update(tree_map(lambda p: mx.array(p, dtype=mx.float32), parent.parameters()))
        result.train(parent.training)
        return result

    def __call__(self, pieces, aux, moves, legal, history):
        """Moves contain source, target and promotion. History is clock/100, repeats/2."""
        safe = mx.where(legal[..., None], moves, 0)
        view = _MoveReadout(self, safe, history)
        policy, value, _ = EchoModel.__call__(view, pieces, aux, safe, legal)
        baseline = mx.broadcast_to(value[:, None, None], (*legal.shape, 1))
        wdl = self.wdl(mx.concatenate([view.state, view.judgment, baseline], axis=-1))
        underpromotion = (safe[..., 2] > 0) & (safe[..., 2] < 5)
        policy = policy + (wdl[..., 2] - wdl[..., 0]) - 6. * underpromotion
        return mx.where(legal, policy, -1e9), value, mx.where(legal[..., None], wdl, 0.)
