"""Scoped BF16 operator experiments for the optional Echo timing subprocess.

Wrap construction, capture, replay and export in implementation(name). These
switches are process-wide. Run one comparison at a time. All modes retain the
FP32 implementation and the original shared parameter casts.
"""

from contextlib import contextmanager, nullcontext

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmarks.models import rev2_torch as echo


MODES = ("reference", "native", "sdpa")
_block, _gelu, _norm = echo._Block.forward, echo._GAB.gelu, echo._norm


def _native_gelu(gab, x):
    return F.gelu(x) if x.dtype == torch.bfloat16 else _gelu(gab, x)


def _native_norm(x, params):
    if x.dtype != torch.bfloat16:
        return _norm(x, params)
    return F.layer_norm(x, (x.shape[-1],), *params, eps=1e-5)


def _rms(x, weight):
    return F.rms_norm(x, (x.shape[-1],), weight, eps=echo.EPS)


def _attention(q, k, v, bias, scale):
    """Combine scaling and the differentiable board bias in a single batched product."""
    scores = torch.baddbmm(bias.flatten(0, 1), q.flatten(0, 1),
                            k.flatten(0, 1).transpose(1, 2), alpha=scale)
    return torch.bmm(scores.softmax(-1), v.flatten(0, 1)).view_as(q)


def _sdpa(q, k, v, bias, scale):
    return F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=scale)


def _forward(attention):
    def forward(block, x, weights, templates, relative, masks):
        if x.dtype != torch.bfloat16:
            return _block(block, x, weights, templates, relative, masks)
        n1, qkv, qn, kn, proj, gab, n2, up, down = weights
        b, t, d = x.shape
        y = _rms(x, n1)
        projected = F.linear(y, qkv).reshape(b, t, 3, block.h, d // block.h)
        # Reorder once so Q, K and V have contiguous token and channel axes.
        q, k, v = projected.permute(2, 0, 3, 1, 4).contiguous().unbind(0)
        q, k = _rms(q, qn), _rms(k, kn)
        bias = block.gab(y, gab, templates, relative, masks)
        attended = attention(q, k, v, bias, block.scale)
        x = x + F.linear(attended.transpose(1, 2).reshape(b, t, d), proj)
        gate, content = F.linear(_rms(x, n2), up).chunk(2, dim=-1)
        return x + F.linear(F.silu(gate) * content, down)

    return forward


@contextmanager
def implementation(name):
    """Select a block for this benchmark, preserving independent GAB bank overrides.

    SDPA allows the efficient and math kernels for differentiable dense masks.
    Kernel selection depends on the installed backend. A successful run alone
    does not establish that fused attention ran.
    """
    if name not in MODES:
        raise ValueError(f"Unknown Echo implementation {name!r}")
    previous = echo._Block.forward, echo._GAB.gelu, echo._norm
    kernels = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    with sdpa_kernel(kernels) if name == "sdpa" else nullcontext():
        try:
            if name == "reference":
                echo._Block.forward, echo._GAB.gelu, echo._norm = _block, _gelu, _norm
            else:
                echo._Block.forward = _forward(_sdpa if name == "sdpa" else _attention)
                echo._GAB.gelu, echo._norm = _native_gelu, _native_norm
            yield
        finally:
            echo._Block.forward, echo._GAB.gelu, echo._norm = previous
