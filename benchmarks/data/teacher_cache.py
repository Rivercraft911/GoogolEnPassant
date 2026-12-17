"""Cache a square-to-square teacher policy in the student's legal move order."""

import mlx.core as mx
import numpy as np

from gep.data.prepare import validate_inputs


def compiled_teacher(policy):
    """Compile one FP32 teacher. The callable returns 64 by 64 move logits."""
    @mx.compile
    def predict(pieces, aux, moves, count):
        logits = policy(pieces, aux)
        if logits.shape != (len(pieces), 64, 64) or logits.dtype != mx.float32:
            raise ValueError("Expected float32 logits on 64 by 64 squares")
        ids = 64 * moves[:, :, 0] + moves[:, :, 1]
        legal = mx.arange(moves.shape[1]) < count[:, None]
        selected = mx.take_along_axis(logits.reshape(len(pieces), 4096), ids, axis=1)
        return mx.softmax(mx.where(legal, selected, -1e9), axis=1)
    return predict


def legal_targets(predict, data, *, batch=64, check=lambda: None):
    """Keep at most two batches in flight. Preserve every row and legal slot."""
    if batch < 1:
        raise ValueError("Expected a positive batch size")
    args = [data[k] for k in ("x", "aux", "m", "count")]
    legal = validate_inputs(*args, minimum=2)
    out = np.empty(legal.shape, np.float32)
    pending = None
    for start in range(0, len(out), batch):
        check()
        rows = slice(start, start + batch)
        chunk = predict(*(mx.array(x[rows], mx.int32) for x in args))
        mx.async_eval(chunk)
        if pending is not None:
            previous, result = pending
            out[previous] = np.asarray(result)
        pending = rows, chunk
    rows, result = pending
    out[rows] = np.asarray(result)
    if (not np.isfinite(out).all() or (out < 0).any() or out[~legal].any()
            or not np.allclose(out.sum(1), 1., rtol=0, atol=2e-6)):
        raise ValueError("Invalid teacher distributions")
    return out
