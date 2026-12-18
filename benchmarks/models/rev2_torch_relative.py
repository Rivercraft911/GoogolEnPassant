"""Optional Rev 2 Torch relative-position experiments, scoped to a worker.

The 15 by 15 lookup and FP32 adjoint follow training/rev2_cuda_relative.py.
The GAB encoder follows rev2_torch._GAB and gep.models.backbone (licenses/Pawn.txt).
"""

from contextlib import contextmanager
from functools import cache
from unittest.mock import patch

import torch
from torch.nn import functional as F

from benchmarks.models import rev2_torch as echo


try:
    import triton
    import triton.language as tl
except ModuleNotFoundError:
    triton = None


if triton is not None:
    @triton.jit
    def _gather_add(table, relative, visible, output):
        # Eight complete tiles per board/head. Round only the final addition.
        tile = tl.program_id(0)
        pos = tile * 512 + tl.arange(0, 512)
        index = tl.load(relative + pos % 4096).to(tl.int32)
        bias = tl.load(table + (tile // 8) * 225 + index)
        ray = tl.load(visible + pos)
        tl.store(output + pos, bias.to(tl.float32) + ray.to(tl.float32))

    @triton.jit
    def _reduce(cot, inverse, output):
        # One writer per displacement. Adjacent lanes read nearby keys for
        # the same query. The padded inverse occupies 32 KiB across all rows.
        tile = tl.program_id(0)
        row = tile // 8
        d = (tile % 8) * 32 + tl.arange(0, 32)
        q = tl.arange(0, 64)
        pos = tl.load(inverse + q[:, None] * 256 + d[None, :]).to(tl.int32)
        values = tl.load(cot + row * 4096 + pos, mask=pos >= 0, other=0.)
        total = tl.sum(values.to(tl.float32), axis=0)
        tl.store(output + row * 225 + d, total, mask=d < 225)


@torch.inference_mode(False)
def _inverse(relative):
    """A fixed query has at most one key at each displacement."""
    pairs = torch.arange(4096, device=relative.device, dtype=torch.int16)
    inverse = pairs.new_full((64, 256), -1)
    inverse[:, :225].scatter_(1, relative.view(64, 64), pairs.view(64, 64))
    return inverse


class _Relative(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table, relative, visible, inverse):
        if (table.shape[-1:] != (225,) or visible.shape != (*table.shape[:-1], 4096)
                or relative.shape != (4096,) or inverse.shape != (64, 256)
                or not 0 < table.numel() // 225 < 2**19):
            raise ValueError("Expected complete rows of 225 offsets and 4096 query/key pairs")
        if (table.dtype not in (torch.float32, torch.bfloat16) or visible.dtype != table.dtype
                or relative.dtype != torch.int64 or inverse.dtype != torch.int16
                or any(t.device != table.device for t in (relative, visible, inverse))):
            raise ValueError("Expected FP32 or BF16 rows with matching geometry on one device")
        ctx.save_for_backward(inverse)
        if not table.is_cuda:
            return table.index_select(-1, relative) + visible
        if triton is None:
            raise RuntimeError("The CUDA relative kernel requires Triton")
        result = torch.empty_like(visible, memory_format=torch.contiguous_format)
        _gather_add[(result.numel() // 512,)](table.contiguous(), relative.contiguous(),
                                            visible.contiguous(), result)
        return result

    @staticmethod
    def backward(ctx, cot):
        inverse, = ctx.saved_tensors
        if cot.is_cuda:
            grad = cot.new_empty((*cot.shape[:-1], 225))
            _reduce[(cot.numel() // 512,)](cot.contiguous(), inverse.contiguous(), grad)
        else:
            pos = inverse[:, :225].long()
            values = torch.where(pos >= 0, cot[..., pos], 0.)
            grad = values.sum(-2, dtype=torch.float32).to(cot.dtype)
        return grad, None, cot, None


@torch.inference_mode(False)
def check_relative(device="cuda"):
    """Check both kernels before capture. Dyadic sums are exact in FP32."""
    ids = torch.from_numpy(echo._geometry()["relative"])
    relative = ids.to(device)
    inverse = _inverse(relative)
    for heads, dtype in ((4, torch.float32), (6, torch.bfloat16)):
        def values(width, offset):
            data = torch.arange(3 * heads * width, device="cpu").view(3, width, heads)
            return (((data * 43 + offset) % 255 - 127) / 64).to(dtype).transpose(1, 2)

        table, visible, cot = values(225, 5), values(4096, 9), values(4096, 19)
        expected = table.index_select(-1, ids) + visible
        grad = torch.zeros_like(table, dtype=torch.float32)
        grad.scatter_add_(-1, ids.expand_as(cot), cot.float())
        x = table.to(device).requires_grad_()
        y = visible.to(device).requires_grad_()
        out = _Relative.apply(x, relative, y, inverse)
        dx, dy = torch.autograd.grad(out, (x, y), cot.to(device))
        for actual, wanted in ((out, expected), (dx, grad.to(dtype)), (dy, cot)):
            torch.testing.assert_close(actual.detach().cpu(), wanted, atol=0., rtol=0.)
    return True


@contextmanager
def implementation(name):
    """Wrap model construction, warmup and capture. Retain each model for replay."""
    if name == "baseline":
        yield
        return
    if name not in ("expanded", "relative"):
        raise ValueError("Unknown Torch relative implementation")

    # Share the inverse of each model's immutable geometry between blocks.
    inverse = cache(_inverse)

    def forward(self, x, weights, templates, relative, masks):
        b = x.shape[0]
        compress, norm1, mix, norm2 = weights
        z = x.reshape(b, 256, -1).sum(-1) * self.pool
        z = echo._norm(self.gelu(F.linear(z, *compress)), norm1)
        z = echo._norm(self.gelu(F.linear(z, *mix)).reshape(b, self.h, 20), norm2)
        features = z[..., :16].contiguous()
        visible = z[..., 16:] @ masks
        if name == "expanded":
            # Gather 17 template columns instead of one row per board/head.
            # Accumulate repeated rows in FP32 and return BF16 leaf gradients.
            expanded = [t.float().index_select(0, relative).to(t.dtype) for t in templates]
            bias = F.linear(features, *expanded) + visible
        else:
            table = F.linear(features, *templates)
            if not hasattr(self, "_relative_inverse"):
                # Retain captured storage past context exit without adding checkpoint keys.
                self.register_buffer("_relative_inverse", inverse(relative), persistent=False)
            bias = _Relative.apply(table, relative, visible, self._relative_inverse)
        return bias.reshape(b, self.h, 64, 64)

    with patch.object(echo._GAB, "forward", forward):
        yield
