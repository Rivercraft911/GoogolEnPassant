"""Optional PyTorch Echo for comparison with the split-QKV Rev 2 trainer.

Load the flat MLX tensor dictionary with strict=True for matched weights.
Keep the model in float32. Only blocks and templates use the requested
compute precision. Forward and backward use static tensor shapes.

Board encoder adapted from gep.models.backbone (see licenses/Pawn.txt).
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SIZES = {"blunder": (96, 4, 192), "book": (144, 6, 304)}
EPS = 2**-23


def _geometry():
    """Relative displacement, aligned rays and squares strictly between endpoints."""
    y, x = np.divmod(np.arange(64), 8)
    dy, dx = y[:, None] - y, x[:, None] - x
    relative = (dy + 7) * 15 + dx + 7
    straight = (dy == 0) ^ (dx == 0)
    diagonal = (abs(dy) == abs(dx)) & (dy != 0)
    distance = np.maximum(abs(dy), abs(dx))
    step = 8 * np.sign(dy) + np.sign(dx)
    between = np.zeros((64, 4096), dtype=np.float32)
    for k in range(1, 7):
        i, j = np.nonzero((straight | diagonal) & (distance > k))
        between[j + k * step[i, j], 64 * i + j] = 1
    return dict(relative=relative.ravel(), rays=np.stack([straight, diagonal]).reshape(2, -1),
                between=between)


def _scalar(value, dtype):
    # MLX rounds the scalar operand before the operation. Do this only at construction.
    return torch.tensor(value, dtype=dtype, device="cpu").item()


def _affine(layer, dtype):
    return layer.weight.to(dtype), layer.bias.to(dtype)


def _rms(x, weight):
    # The normalized output rounds to the compute dtype before the affine transform.
    return F.rms_norm(x, (x.shape[-1],), eps=EPS) * weight


def _norm(x, params):
    y = F.layer_norm(x.float(), (x.shape[-1],), eps=1e-5)
    return y.to(x.dtype) * params[0] + params[1]


class _Sigmoid(torch.autograd.Function):
    """Match the BF16 sigmoid and keep only its output for the backward pass."""

    @staticmethod
    def forward(x):
        # The CPU reference rounds exp(abs(x)) before the reciprocal in FP32.
        tail = (1 + x.abs().exp().float()).reciprocal()
        return torch.where(x >= 0, 1 - tail, tail).to(x.dtype)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(output)

    @staticmethod
    def backward(ctx, grad):
        y, = ctx.saved_tensors
        return grad * (y * (1 - y))


class _Softmax(torch.autograd.Function):
    """Round the weighted gradient before reducing, as in the BF16 reference."""

    @staticmethod
    def forward(x):
        return x.softmax(-1)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(output)

    @staticmethod
    def backward(ctx, grad):
        y, = ctx.saved_tensors
        product = y * grad
        return product - y * product.sum(-1, keepdim=True)


def _silu(x):
    return x * (_Sigmoid.apply(x) if x.dtype == torch.bfloat16 else x.sigmoid())


class _GAB(nn.Module):
    """Board-conditioned mixing of relative templates and four visibility maps."""

    def __init__(self, dim, heads, dtype):
        super().__init__()
        self.h = heads
        self.pool = _scalar(4 / dim, dtype)
        self.sqrt2 = _scalar(2**.5, dtype)
        self.compress = nn.Linear(256, 32)
        self.norm1 = nn.LayerNorm(32)
        self.mix = nn.Linear(32, heads * 20)
        self.norm2 = nn.LayerNorm(20)

    def cast(self, dtype):
        return tuple(_affine(m, dtype) for m in (self.compress, self.norm1, self.mix, self.norm2))

    def gelu(self, x):
        return x * (1 + torch.erf(x / self.sqrt2)) * .5

    def forward(self, x, weights, templates, relative, masks):
        b = x.shape[0]
        compress, norm1, mix, norm2 = weights
        z = x.reshape(b, 256, -1).sum(-1) * self.pool
        z = _norm(self.gelu(F.linear(z, *compress)), norm1)
        z = _norm(self.gelu(F.linear(z, *mix)).reshape(b, self.h, 20), norm2)
        # Keep the bias in addmm. A strided slice may round the product first.
        bank = F.linear(z[..., :16].contiguous(), *templates).index_select(-1, relative)
        return (bank + z[..., 16:] @ masks).reshape(b, self.h, 64, 64)


class _Block(nn.Module):
    def __init__(self, dim, heads, hidden, dtype):
        super().__init__()
        self.h = heads
        self.scale = _scalar((dim // heads)**-.5, dtype)
        self.n1 = nn.RMSNorm(dim, eps=EPS)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.qn = nn.RMSNorm(dim // heads, eps=EPS)
        self.kn = nn.RMSNorm(dim // heads, eps=EPS)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.gab = _GAB(dim, heads, dtype)
        self.n2 = nn.RMSNorm(dim, eps=EPS)
        self.up = nn.Linear(dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.down.weight)

    def cast(self, dtype):
        return (self.n1.weight.to(dtype), self.qkv.weight.to(dtype), self.qn.weight.to(dtype),
                self.kn.weight.to(dtype), self.proj.weight.to(dtype), self.gab.cast(dtype),
                self.n2.weight.to(dtype), self.up.weight.to(dtype), self.down.weight.to(dtype))

    def forward(self, x, weights, templates, relative, masks):
        n1, qkv, qn, kn, proj, gab, n2, up, down = weights
        b, t, d = x.shape
        y = _rms(x, n1)
        projected = F.linear(y, qkv).reshape(b, t, 3, self.h, d // self.h)
        q, k, v = (p.transpose(1, 2) for p in projected.unbind(2))
        q, k = _rms(q, qn), _rms(k, kn)
        bias = self.gab(y, gab, templates, relative, masks)
        # Scaling Q first and rounding both products matches the MLX fallback.
        logits = (q * self.scale) @ k.transpose(-2, -1) + bias
        probs = _Softmax.apply(logits) if x.dtype == torch.bfloat16 else logits.softmax(-1)
        attended = probs @ v
        x = x + F.linear(attended.transpose(1, 2).reshape(b, t, d), proj)
        gate, content = F.linear(_rms(x, n2), up).chunk(2, dim=-1)
        return x + F.linear(_silu(gate) * content, down)


class Echo(nn.Module):
    """The shared four-block, two-pass model with two move reads and four slots."""

    def __init__(self, size="blunder", precision="bf16"):
        super().__init__()
        if size not in SIZES or precision not in ("fp32", "bf16"):
            raise ValueError("Expected blunder or book with fp32 or bf16 precision")
        self.size, self.precision = size, precision
        self.dtype = torch.bfloat16 if precision == "bf16" else torch.float32
        self.passes = 2
        d, heads, hidden = SIZES[size]
        self.piece = nn.Embedding(13, d)
        self.square = nn.Parameter(torch.randn(64, d) * .02)
        for name, array in _geometry().items():
            self.register_buffer(name, torch.from_numpy(array).to(self.square.device), persistent=False)
        self.castle = nn.Embedding(16, d)
        self.ep = nn.Embedding(9, d)
        for embedding in (self.piece, self.castle, self.ep):
            nn.init.normal_(embedding.weight, std=d**-.5)
        self.templates = nn.Linear(16, 225)
        self.blocks = nn.ModuleList(_Block(d, heads, hidden, self.dtype) for _ in range(4))
        self.norm = nn.RMSNorm(d, eps=EPS)
        self.pq = nn.Linear(d, 32)
        self.pk = nn.Linear(d, 32)
        self.v1 = nn.Linear(d, 4)
        self.v2 = nn.Linear(256, 32)
        self.v3 = nn.Linear(32, 1)
        self.query = nn.Linear(2 * d, 64)
        self.key = nn.Linear(d, 64)
        self.content = nn.Linear(d, 32)
        self.slots = nn.Parameter(torch.randn(4, 64) * .5)
        self.exchange = nn.Linear(32, 32, bias=False)
        self.judge = nn.Linear(128, 32)
        self.delta = nn.Linear(32, 1, bias=False)
        self.float()

    def sightlines(self, pieces):
        n = ((pieces != 0).float() @ self.between)[:, None]
        return torch.cat([self.rays & (n == 0), self.rays & (n == 1)], 1).to(self.dtype)

    def features(self, pieces, aux):
        x = self.piece(pieces) + self.square
        x = (x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None]).to(self.dtype)
        masks = self.sightlines(pieces)
        # Share the cast leaves across both passes, including their BF16 gradients.
        templates = _affine(self.templates, self.dtype)
        weights = [block.cast(self.dtype) for block in self.blocks]
        for _ in range(self.passes):
            for block, w in zip(self.blocks, weights):
                x = block(x, w, templates, self.relative, masks)
        return self.norm(x.float())

    def forward(self, pieces, aux, moves, legal, refine=True, *, with_hidden=False):
        if with_hidden and not refine:
            raise ValueError("Move features require the judge")
        x = self.features(pieces, aux)
        b, n, _ = moves.shape
        indices = moves.masked_fill(~legal[..., None], 0).reshape(b, 2*n, 1)
        pair = x.gather(1, indices.expand(-1, -1, x.shape[-1])).reshape(b, n, 2*x.shape[-1])
        start, end = pair.chunk(2, -1)
        direct = (self.pq(start) * self.pk(end)).sum(-1) * 32**-.5
        value = self.v3(F.gelu(self.v2(F.gelu(self.v1(x)).flatten(1)))).squeeze(-1)

        def heads(t):
            return t.reshape(b, t.shape[1], 2, 32).transpose(1, 2)

        keys = heads(self.key(x))
        content = self.content(x)[:, None].expand(-1, 2, -1, -1)
        q = torch.cat([heads(self.query(pair)), heads(self.slots.expand(b, -1, -1))], 2)
        first = (q @ keys.transpose(-2, -1)) * 32**-.5
        read = first.softmax(-1) @ content
        q = q + self.exchange(read.flip(1))
        keys = torch.cat([keys, q[:, :, n:]], 2)
        content = torch.cat([content, read[:, :, n:]], 2)
        q = q[:, :, :n]
        scores = (q @ keys.transpose(-2, -1)) * 32**-.5
        if refine:
            summary = scores.softmax(-1) @ content
            evidence = torch.cat([q, summary], -1).transpose(1, 2).reshape(b, n, 128)
            hidden = F.silu(self.judge(evidence))
            direct = direct + self.delta(hidden).squeeze(-1)
        outputs = direct.masked_fill(~legal, -1e9), value, scores[..., :64].transpose(1, 2)
        return (*outputs, hidden) if with_hidden else outputs
