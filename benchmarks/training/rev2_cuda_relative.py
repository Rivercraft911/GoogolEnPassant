"""Optional MLX CUDA lookup for Echo's learned 15 by 15 displacement table.

Use relative as the split encoder's static _relative method before tracing a
training step. The lookup is independent for each leading index (board, head).
"""
from functools import cache

import mlx.core as mx


# All launches use complete groups of 256. Each row has exactly 16 such
# groups in the forward kernel and one group in the backward kernel.
_FORWARD = """
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int q = (i >> 6) & 63;
    const int k = i & 63;
    const int dy = (q >> 3) - (k >> 3);
    const int dx = (q & 7) - (k & 7);
    out[i] = learned[(i >> 12) * 225 + 112 + 15 * dy + dx];
"""

_BACKWARD = """
    const int row = int(blockIdx.x);
    const int r = int(threadIdx.x);
    // Coalesced reads. Padding spreads equal-file addresses over shared banks.
    __shared__ float tile[64 * 65];
    #pragma unroll
    for (int i = r; i < 4096; i += 256) {
        tile[i + (i >> 6)] = float(cot[row * 4096 + i]);
    }
    __syncthreads();
    if (r >= 225) return;

    // Each displacement owns a rectangle of legal query/key pairs.
    const int dx = r % 15 - 7;
    const int dy = r / 15 - 7;
    const int q = (dy > 0 ? dy * 8 : 0) + (dx > 0 ? dx : 0);
    const int k = q - (dy * 8 + dx);
    const int nx = 8 - (dx > 0 ? dx : -dx);
    const int ny = 8 - (dy > 0 ? dy : -dy);
    float sum = 0.0f;
    for (int y = 0; y < ny; ++y) {
        // Moving both endpoints one file advances 65 + 1 shared slots.
        const int start = q * 65 + k + y * (8 * 66);
        for (int x = 0; x < nx; ++x) sum += tile[start + x * 66];
    }
    out[row * 225 + r] = T(sum);
"""


@cache
def _kernels():
    if not mx.cuda.is_available():
        raise RuntimeError("relative requires MLX CUDA")
    return (
        mx.fast.cuda_kernel(name="echo_relative_expand", input_names=["learned"],
                            output_names=["out"], source=_FORWARD, ensure_row_contiguous=True),
        mx.fast.cuda_kernel(name="echo_relative_reduce", input_names=["cot"],
                            output_names=["out"], source=_BACKWARD, ensure_row_contiguous=True),
    )


def _rows(learned):
    if not learned.ndim or learned.shape[-1] != 225:
        raise ValueError("Expected a final dimension of 225 relative coefficients")
    if learned.dtype not in (mx.float32, mx.bfloat16, mx.float16):
        raise TypeError("Expected float32, bfloat16 or float16 coefficients")
    rows = learned.size // 225
    if not 0 < rows < 2**19:
        raise ValueError("Expanded grid must fit in a positive signed 32-bit integer")
    return rows


@mx.custom_function
def relative(learned):
    """Expand [..., 225] to [..., 4096] in query-major order on CUDA."""
    rows = _rows(learned)
    forward, _ = _kernels()
    return forward(inputs=[learned], template=[("T", learned.dtype)],
                   grid=(rows * 4096, 1, 1), threadgroup=(256, 1, 1),
                   output_shapes=[learned.shape[:-1] + (4096,)], output_dtypes=[learned.dtype])[0]


@relative.vjp
def _vjp(learned, cot, output):
    rows = _rows(learned)
    if cot.shape != output.shape:
        raise ValueError("Expected one gradient per query/key pair")
    _, backward = _kernels()
    return backward(inputs=[cot.astype(learned.dtype)], template=[("T", learned.dtype)],
                    grid=(rows * 256, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[learned.shape], output_dtypes=[learned.dtype])[0]


def relative_cpu(learned):
    """Reference for CPU tests. Casting before the gather accumulates its VJP in FP32."""
    from gep.models.backbone import REL

    _rows(learned)
    return mx.take(learned.astype(mx.float32), REL, axis=-1).astype(learned.dtype)
