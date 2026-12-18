"""Teach Echo to forecast a change in value after its move and a reply.

Construct FutureValueEcho(parent) from a standard Echo. Only the judge and
the new projection train. Use with_predictions for the auxiliary losses,
then fold() to get an ordinary EchoModel for inference. Future positions
are training targets only. The scalar predicts a change in expected points
and the orthogonal vector predicts the remaining hidden feature changes.
"""

import mlx.core as mx
from mlx.utils import tree_map

from benchmarks.models.rev2 import _Echo
from gep.models.echo import EchoModel


class _MoveReadout:
    """Intercept one call to Echo's final scorer without mutating the model."""

    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    def delta(self, hidden):
        self.scalar, self.orthogonal = self.model.predict_change(hidden)
        return self.model.delta(hidden) + 2 * self.scalar[..., None]


class _Forecast:
    """Use 1,024 temporary weights to connect future predictions to move choice."""

    def _attach(self, parent):
        self.update(tree_map(mx.array, parent.parameters()))
        self._validate_direction()
        self.projection = mx.zeros((32, 32))
        self.freeze()
        self.unfreeze(keys=["projection"], recurse=False)
        self.judge.unfreeze()
        self.train(parent.training)

    def _validate_direction(self):
        # Check when attaching or exporting, outside the gradient trace.
        w = self.v3.weight
        if w.shape != (1, 32):
            raise ValueError("Expected one 32-dimensional value direction")
        norm = mx.linalg.norm(w.astype(mx.float32))
        if not (mx.isfinite(norm) & (norm > 0)).item():
            raise ValueError("The value direction must have finite positive norm")

    def direction(self):
        """Use the frozen value head's unit direction, excluding its bias."""
        w = mx.stop_gradient(self.v3.weight[0].astype(mx.float32))
        return w / mx.linalg.norm(w)

    def predict_change(self, hidden):
        """Predict scalar and orthogonal changes from Echo's 32 judge activations."""
        e = self.direction()
        change = hidden @ self.projection.T
        scalar = (change * e).sum(axis=-1)
        return scalar, change - scalar[..., None] * e

    def with_predictions(self, pieces, aux, moves, legal):
        """Return the usual Echo tuple and two predictions, zeroed on padding."""
        view = _MoveReadout(self)
        outputs = EchoModel.__call__(view, pieces, aux, moves, legal)
        return outputs, mx.where(legal, view.scalar, 0), mx.where(
            legal[..., None], view.orthogonal, 0
        )

    def __call__(self, pieces, aux, moves, legal, refine=True):
        if not refine:
            return super().__call__(pieces, aux, moves, legal, refine=False)
        return self.with_predictions(pieces, aux, moves, legal)[0]

    def fold(self):
        """Export a separate Echo with the scalar correction in its final weight."""
        self._validate_direction()
        result = self._plain()
        params = self.parameters()
        projection = params.pop("projection")
        weight = self.delta.weight + 2 * (self.direction()[None] @ projection)
        if not mx.isfinite(weight).all().item():
            raise ValueError("Cannot export a non-finite move correction")
        params["delta"]["weight"] = weight
        result.update(tree_map(mx.array, params))
        result.eval()
        return result


class FutureValueEcho(_Forecast, EchoModel):
    def __init__(self, parent):
        if type(parent) is not EchoModel or parent.passes != 2:
            raise ValueError("Expected a standard two-pass EchoModel")
        super().__init__(rounds=parent.rounds, use_slots=parent.use_slots)
        self._attach(parent)

    def _plain(self):
        return EchoModel(rounds=self.rounds, use_slots=self.use_slots)


class FutureValueStudent(_Forecast, _Echo):
    """Preserve the split-QKV implementation on both Rev 2 widths."""

    def __init__(self, parent, size):
        if size not in ("blunder", "book") or type(parent) is not _Echo or parent.passes != 2:
            raise ValueError("Expected a two-pass Rev 2 Echo")
        super().__init__(size)
        if parent.cfg.dim != self.cfg.dim:
            raise ValueError("Wrong parent width")
        self.size_name = size
        self._attach(parent)

    def _plain(self):
        return _Echo(self.size_name)
