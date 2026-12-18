"""Graph-capturable Torch update for the Rev 2 release recipe.

Partition and FP32 masters follow gep.training.scale_core and d3xvn/pawn
(licenses/Pawn.txt). Equations and defaults follow MLX 0.32.5,
mlx/optimizers/{optimizers,schedulers}.py (Apple Inc., MIT), including the
five-step Muon polynomial from https://kellerjordan.github.io/posts/muon/.
"""

import torch


def _schedule(steps, warmup, device):
    """Look up both rates on device with the pre-increment step."""
    if steps < 4 or warmup < 1:
        raise ValueError("Expected at least four steps and positive warmup")
    end = int(steps * .75)
    warm = min(warmup, end // 2)
    t = torch.arange(steps + 1, dtype=torch.float32, device=device)

    def rates(peak):
        # MLX rounds the slope to float32 before multiplying by the offset.
        decay = (t - end) * (-peak / (steps - end)) + peak
        return torch.where(t < warm, t * (peak / warm), torch.where(t < end, peak, decay))

    return torch.stack([rates(.02), rates(.003)], dim=1)


def _orthogonalize(x):
    """Independent Frobenius norms and small Gram matrices for each batch."""
    x.div_(torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True).add_(1e-7))
    tall = x.size(-2) > x.size(-1)
    for _ in range(5):
        # For tall weights multiply on the right to keep the output contiguous.
        gram = torch.bmm(x.mT, x) if tall else torch.bmm(x, x.mT)
        poly = torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
        left, right = (x, poly) if tall else (poly, x)
        x = torch.baddbmm(x, left, right, beta=3.4445)
    return x


class Optimizer:
    """Update FP32 leaves after backprop through the model's BF16 casts.

    Construct after moving the model to its final device. Call step outside
    autocast with FP32 matmuls. The caller manages gradients and restores the
    original model weights separately when resetting after graph warmup.
    """

    def __init__(self, model, steps, warmup=256):
        params = dict(model.named_parameters())
        if not params:
            raise ValueError("Expected model parameters")
        device = next(iter(params.values())).device
        groups = {}
        self._params = params
        self._adam, self._m, self._v = [], [], []
        self.state = {}
        for name, p in params.items():
            if p.dtype != torch.float32 or p.device != device:
                raise ValueError(f"Expected FP32 masters on one device at {name}")
            if name.startswith("blocks.") and p.ndim == 2:
                groups.setdefault(p.shape, []).append((name, p))
            else:
                m, v = torch.zeros_like(p), torch.zeros_like(p)
                self._adam.append(p)
                self._m.append(m)
                self._v.append(v)
                self.state[name] = dict(m=m, v=v)

        self._muon = []
        self._velocity = []
        scales = []
        for (rows, cols), group in groups.items():
            names, weights = zip(*group)
            self._muon.append(weights)
            velocity = weights[0].new_zeros(len(group), rows, cols)
            self._velocity.append(velocity)
            scales.append(max(1, rows / cols) ** .5)
            for name, v in zip(names, velocity.unbind()):
                self.state[name] = dict(v=v)
        self._scales = torch.tensor(scales, dtype=torch.float32, device=device)
        self._schedule = _schedule(steps, warmup, device)
        self.rates = torch.zeros(2, dtype=torch.float32, device=device)
        self.step_number = torch.zeros((), dtype=torch.int64, device=device)

    @torch.no_grad()
    def reset(self):
        """Reset optimizer state without invalidating captured storage."""
        torch._foreach_zero_(self._velocity + self._m + self._v)
        self.rates.zero_()
        self.step_number.zero_()

    @torch.no_grad()
    def step(self):
        """Consume dense FP32 gradients without clearing or mutating them."""
        for name, p in self._params.items():
            if p.grad is None:
                raise ValueError(f"Missing gradient at {name}")
        grads = [torch.stack([p.grad for p in group]) for group in self._muon]
        adam = [p.grad for p in self._adam]
        index = self.step_number.clamp_max(len(self._schedule) - 1)
        torch.index_select(self._schedule, 0, index, out=self.rates.view(1, 2))
        self.step_number.add_(1)

        if grads:
            # Nesterov uses the new velocity. Scale gradients once and reuse.
            torch._foreach_mul_(grads, .05)
            torch._foreach_mul_(self._velocity, .95)
            torch._foreach_add_(self._velocity, grads)
            torch._foreach_add_(grads, self._velocity, alpha=.95)
            rates = self._scales * self.rates[0]
            updates = []
            weights = []
            for group, x, lr in zip(self._muon, grads, rates.unbind()):
                updates.extend(_orthogonalize(x).mul_(lr).unbind())
                weights.extend(group)
            torch._foreach_sub_(weights, updates)

        if adam:
            # MLX AdamW has bias correction off by default. Both groups use
            # zero weight decay in the hybrid recipe.
            torch._foreach_mul_(self._m, .9)
            torch._foreach_add_(self._m, torch._foreach_mul(adam, .1))
            torch._foreach_mul_(self._v, .999)
            squares = torch._foreach_mul(adam, adam)
            torch._foreach_mul_(squares, .001)
            torch._foreach_add_(self._v, squares)
            denom = torch._foreach_sqrt(self._v)
            torch._foreach_add_(denom, 1e-8)
            numerator = torch._foreach_mul(self._m, self.rates[1])
            torch._foreach_addcdiv_(self._adam, numerator, denom, value=-1.)
