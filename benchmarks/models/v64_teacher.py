"""Experimental FP32 teacher attention. Never used for playing or production labels by default."""

from functools import lru_cache

import mlx.core as mx


def sdpa(q, k, v, mix, rays, offset):
    """Give MLX the full score bias and let it choose the attention primitive."""
    mask = offset + (mix.transpose(0, 2, 1, 3) @ rays).transpose(0, 2, 1, 3) * 10**-.5
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=10**-.5, mask=mask)


@lru_cache(maxsize=1)
def _kernel():
    # Each SIMD group covers one query and two keys per lane. Keep 64 scores in registers.
    return mx.fast.metal_kernel(
        name="l1_attention_10_64", input_names=["q", "kt", "vt", "mix", "rays", "bias"],
        output_names=["result"], source="""
        const uint t = thread_position_in_grid.x;
        const uint row = t >> 5, lane = t & 31;
        const uint rbase = ((row >> 9)*64 + (row & 63))*640;
        const uint kbase = (row >> 6)*640;
        const uint bbase = (row & 511)*64;
        float2 dot = 0.0f, rel = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 10; ++j) {
            const uint a = kbase + j*64 + lane;
            const uint b = rbase + j*64 + lane;
            dot += q[row*10+j] * float2(kt[a],kt[a+32]);
            rel += mix[row*10+j] * float2(rays[b],rays[b+32]);
        }
        const float scale = 0.31622776601683794f;
        float2 z = dot*scale + (float2(bias[bbase+lane],bias[bbase+lane+32]) + rel*scale);
        z = metal::exp(z-simd_max(metal::max(z.x,z.y)));
        z /= simd_sum(z.x+z.y);
        #pragma unroll
        for (uint j = 0; j < 10; ++j) {
            const uint a = kbase + j*64 + lane;
            const float val = simd_sum(z.x*vt[a]+z.y*vt[a+32]);
            if (lane == j) result[row*10+j] = val;
        }
        """)


def fused(q, k, v, mix, rays, offset):
    expected = (len(q), 8, 64, 10)
    if (any(x.dtype != mx.float32 for x in (q, k, v, mix, rays, offset))
            or any(x.shape != expected for x in (q, k, v, mix))
            or rays.shape != (len(q), 64, 10, 64) or offset.shape != (1, 8, 64, 64)):
        raise ValueError("Expected L1-long FP32 tensors with 64 queries and ten channels")
    return _kernel()(inputs=[q, k.swapaxes(-2, -1), v.swapaxes(-2, -1), mix, rays, offset],
                     grid=(len(q)*8*64*32, 1, 1), threadgroup=(128, 1, 1),
                     output_shapes=[q.shape], output_dtypes=[mx.float32])[0]
