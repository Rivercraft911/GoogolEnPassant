"""Probe a Metal implementation that preserves MLX's matrix reductions for L1-long.

The baseline uses FP32 matrix instructions, a softmax of four consecutive
scores per active lane and a final matrix product. Keep those operations
while avoiding intermediate buffers. A complete cache must still pass
byte-level equality before it can be used in an existing series.
"""

from functools import lru_cache

import mlx.core as mx

# The 8 x 8 fragment mapping follows the public Apple MLX Steel matrix layout.
# Each lane owns two adjacent columns. The low bit selects a two-column pair.
_TILE = """
    const uint gid = thread_position_in_grid.x;
    const uint group = gid / 256;
    const uint lane = gid & 31;
    const uint warp = (gid >> 5) & 7;
    const uint r = ((lane >> 1) & 3) | ((lane >> 2) & 4);
    const uint c = ((lane & 1) << 1) | ((lane >> 1) & 4);
    const uint j = 8*warp + c;
    const uint board = group / 64;
    const uint first = group * 8;
    const uint row = first + warp;
"""
_SPATIAL = """
    const uint first = board*512 + (group & 63);
    const uint row = first + 64*warp;
"""
_MATMUL = """
    threadgroup float tile[512];
    metal::simdgroup_float8x8 acc = metal::make_filled_simdgroup_matrix<float, 8>(0.f);
    #pragma unroll
    for (uint k0 = 0; k0 < 16; k0 += 8) {
        metal::simdgroup_float8x8 left, right;
        #pragma unroll
        for (uint p = 0; p < 2; ++p) {
            left.thread_elements()[p] = k0+c+p < 10 ? LEFT : 0.f;
            right.thread_elements()[p] = k0+r < 10 ? RIGHT : 0.f;
        }
        metal::simdgroup_float8x8 next;
        metal::simdgroup_multiply_accumulate(next, left, right, acc);
        acc = next;
    }
    tile[64*r+j] = acc.thread_elements()[0];
    tile[64*r+j+1] = acc.thread_elements()[1];
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
"""
_NORM = """
    const uint key = (lane & 15) * 4;
    const uint key_rel = (board*512 + (row & 63)*8 + ((row >> 6) & 7))*64 + key;
    const uint key_bias = (row & 511)*64 + key;
    const uint key_abs = row*64 + key;
    constexpr float scale = 0.31622776601683794f;
    float4 z;
    #pragma unroll
    for (uint p = 0; p < 4; ++p) {
        const float qk = DOT;
        const float xy = REL;
        const float bias = base[key_bias + p];
        z[p] = BLEND;
    }
    const float peak = simd_max(metal::max(metal::max(z.x,z.y),metal::max(z.z,z.w)));
    const float4 e = lane < 16 ? metal::fast::exp(z - peak) : float4(0.f);
    const float total = simd_sum(((e.x + e.y) + e.z) + e.w);
    const float4 prob = e * (1.f / total);
    if (lane < 16) {
        #pragma unroll
        for (uint p = 0; p < 4; ++p) {
            WRITE = prob[p];
        }
    }
"""
_VALUE = """
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (warp < 2) {
        metal::simdgroup_float8x8 sum = metal::make_filled_simdgroup_matrix<float, 8>(0.f);
        #pragma unroll
        for (uint k0 = 0; k0 < 64; k0 += 8) {
            metal::simdgroup_float8x8 left, right;
            #pragma unroll
            for (uint p = 0; p < 2; ++p) {
                left.thread_elements()[p] = probs[r*64+k0+c+p];
                right.thread_elements()[p] = j+p < 10 ? vals[((first & ~63u)+k0+r)*10+j+p] : 0.f;
            }
            metal::simdgroup_float8x8 next;
            metal::simdgroup_multiply_accumulate(next, left, right, sum);
            sum = next;
        }
        if (j < 10) {
            result[(first+r)*10+j] = sum.thread_elements()[0];
            result[(first+r)*10+j+1] = sum.thread_elements()[1];
        }
    }
"""


def source(product, value, blend):
    """Leave either matrix product or both to MLX. Preserve the logical order of keys."""
    if product not in ("none", "query", "ray") or (product == "ray" and value):
        raise ValueError("Invalid tile layout")
    if type(blend) is not int or not 0 <= blend < 4:
        raise ValueError("Expected two rounding flags")
    tile = _TILE
    dot, rel = "dots[key_abs+p]", "spatial[key_rel+p]"
    if product == "query":
        dot = "tile[warp*64+key+p]"
        tile += _MATMUL.replace("LEFT", "queries[(first+r)*10+k0+c+p]").replace(
            "RIGHT", "keys[((first & ~63u)+j+p)*10+k0+r]")
    elif product == "ray":
        rel = "tile[warp*64+key+p]"
        tile = tile[:tile.index("    const uint first")] + _SPATIAL
        tile += _MATMUL.replace("LEFT", "mix[(first+r*64)*10+k0+c+p]").replace(
            "RIGHT", "rays[group*640+(k0+r)*64+j+p]")
    xy = "metal::fma(xy,scale,bias)" if blend & 1 else "(bias + xy*scale)"
    blend_expr = f"metal::fma(qk,scale,{xy})" if blend & 2 else f"(qk*scale + {xy})"
    if value:
        tile += "    threadgroup float probs[512];\n"
    return (tile + _NORM.replace("DOT", dot).replace("REL", rel).replace("BLEND", blend_expr)
            .replace("WRITE", "probs[warp*64+key+p]" if value else "result[key_abs+p]")
            + (_VALUE if value else ""))


@lru_cache(maxsize=24)
def kernel(product, value, blend):
    names = ["queries", "keys"] if product == "query" else ["dots"]
    names += ["mix", "rays"] if product == "ray" else ["spatial"]
    names += ["base"] + (["vals"] if value else [])
    return mx.fast.metal_kernel(name=f"tile_{product}_{int(value)}_{blend}",
                                input_names=names, output_names=["result"],
                                source=source(product, value, blend),
                                header="#include <metal_simdgroup_matrix>\n",
                                compile_options={"math_mode": "safe"})


def tile(q, k, v, mix, rays, offset, *, product="none", value=False, blend=0):
    n = len(q)
    if (any(a.dtype != mx.float32 for a in (q, k, v, mix, rays, offset))
            or any(a.shape != (n, 8, 64, 10) for a in (q, k, v, mix))
            or rays.shape != (n, 64, 10, 64) or offset.shape != (1, 8, 64, 64)):
        raise ValueError("Expected FP32 L1-long attention")
    inputs = [q, k] if product == "query" else [q @ k.swapaxes(-1, -2)]
    inputs += [mix, rays] if product == "ray" else [mix.swapaxes(1, 2) @ rays]
    inputs += [offset]+([v] if value else [])
    output = q.shape if value else (n, 8, 64, 64)
    result = kernel(product, value, blend)(inputs=inputs, grid=(n*64*256, 1, 1),
                                          threadgroup=(256, 1, 1), output_shapes=[output],
                                          output_dtypes=[mx.float32])[0]
    return result if value else result @ v
