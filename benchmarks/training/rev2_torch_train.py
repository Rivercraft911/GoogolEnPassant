"""Train Echo across prepared Rev 2 shards with a single captured CUDA update."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from benchmarks.models.rev2_torch import Echo
from benchmarks.training.rev2_torch_optimizer import Optimizer
from benchmarks.training.rev2_torch_steps import as_tensors, capture, run
from benchmarks.training.rev2_torch_tune import methods


ROWS = 500_000
BATCH = 512
WARMUP = 256


@contextmanager
def _runtime(device):
    """Match the single-shard probe while leaving the caller's defaults intact."""
    if device.type == "cpu":
        yield
        return
    if device.type != "cuda":
        raise ValueError("Expected CUDA or CPU")
    with torch.cuda.device(device):
        precision = torch.get_float32_matmul_precision()
        reduction = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        try:
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            torch.cuda.reset_peak_memory_stats()
            yield
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = reduction
            torch.set_float32_matmul_precision(precision)


def _load(path, device, *, rows=None, buffers=None):
    """Validate the six prepared arrays before touching captured input storage."""
    keys = [f"arr_{i}" for i in range(6)]
    with np.load(path, allow_pickle=False) as source:
        if sorted(source.files) != keys:
            raise ValueError("Expected six prepared arrays")
        arrays = [source[key] for key in keys]
    n = len(arrays[0])
    if not n or (rows is not None and n != rows) or arrays[3].ndim != 2:
        raise ValueError("Incomplete input shard")
    m = arrays[3].shape[1]
    shapes = [(n, 64), (n, 2), (n, m, 2), (n, m), (n, m), (n,)]
    dtypes = [np.int32, np.int32, np.int32, np.bool_, np.float32, np.float32]
    if (not m or [a.shape for a in arrays] != shapes or [a.dtype for a in arrays] != dtypes
            or buffers is not None and [tuple(t.shape) for t in buffers] != shapes):
        raise ValueError("Changed input shapes or dtypes")
    if buffers is None:
        return as_tensors(arrays, device)
    for dest, source in zip(buffers, arrays, strict=True):
        dest.copy_(torch.from_numpy(source), non_blocking=True)
    return buffers


class _Shard:
    """The probe's run() checks the local step count. Keep the schedule global."""

    def __init__(self, opt, start):
        self.opt = opt
        self.start = start

    @property
    def step_number(self):
        return self.opt.step_number - self.start

    def step(self):
        self.opt.step()


@torch.no_grad()
def _export(root, size, model, opt, device, check):
    params = list(model.parameters())
    slots = [t for state in opt.state.values() for t in state.values()]
    if not torch.stack([torch.isfinite(t).all() for t in params + slots + [opt.rates]]).all().item():
        raise ArithmeticError("Invalid final model or optimizer state")
    dev = _load(root / "dev-input.npz", device)
    reference = Echo(size=size, precision="fp32").to(device).eval()
    reference.load_state_dict(model.state_dict(), strict=True)
    logits, values = [], []
    for start in range(0, len(dev[0]), 256):
        y, v = reference(*(d[start:start + 256] for d in dev[:4]))[:2]
        logits.append(y)
        values.append(v)
    logits, values = torch.cat(logits).cpu().numpy(), torch.cat(values).cpu().numpy()
    if not np.isfinite(logits).all() or not np.isfinite(values).all():
        raise ArithmeticError("Invalid FP32 predictions")
    check()
    save_file(model.state_dict(), str(root / f"torch-{size}.safetensors"))
    np.savez(root / f"torch-{size}.npz", logits=logits, value=values)


def train(root, size, seed, method, count, check, *, device="cuda"):
    """Run count ordered shards. The CPU path executes eager updates for tests."""
    started = monotonic()
    if type(count) is not int or count < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Expected a positive shard count and nonnegative seed")
    root, device = Path(root), torch.device(device)
    per_shard = (ROWS + BATCH - 1) // BATCH
    check()
    with _runtime(device), methods(method):
        if device.type == "cuda" and method.endswith("+relative"):
            from benchmarks.models.rev2_torch_relative import check_relative
            check_relative(device)
        model = Echo(size=size, precision="bf16").to(device).train()
        initial = load_file(str(root / f"init-{size}.safetensors"), device=str(model.square.device))
        if any(t.dtype != torch.float32 for t in initial.values()):
            raise ValueError("Expected FP32 initial weights")
        opt = Optimizer(model, count * per_shard, warmup=WARMUP)

        def reset():
            model.load_state_dict(initial, strict=True)
            model.zero_grad(set_to_none=True)
            opt.reset()

        reset()
        data, replay = None, None
        info = dict(capture_s=0.)
        curve = []
        for i in range(count):
            check()
            data = _load(root / f"train-{i:02d}.npz", device, rows=ROWS, buffers=data)
            shuffle = np.random.default_rng([seed, i]).permutation(ROWS).astype(np.int32)
            order = torch.as_tensor(shuffle, dtype=torch.long, device=device)
            if i == 0 and order.is_cuda:
                replay, info = capture(model, opt, data, order, BATCH, reset)
            # Release eager tail gradients before returning to the graph's private buffers.
            model.zero_grad(set_to_none=True)
            if opt.step_number.item() != i * per_shard:
                raise ValueError("Wrong optimizer step before shard")
            check()
            start = monotonic()
            losses = run(model, _Shard(opt, i * per_shard), data, order, BATCH, check, replay=replay)
            elapsed = monotonic() - start
            if losses.shape != (per_shard, 2):
                raise ValueError("Incomplete training losses")
            if i == 0:
                if replay is not None:
                    np.testing.assert_allclose(losses[:3], info["initial_losses"], rtol=.002, atol=.003)
                else:
                    info["initial_losses"] = losses[:3].tolist()
            curve.append(dict(positions=(i + 1) * ROWS, step=(i + 1) * per_shard,
                              order=sha256(shuffle.tobytes()).hexdigest(), train_s=elapsed,
                              mean_batch_loss=losses.mean(0).tolist()))
        check()
        _export(root, size, model, opt, device, check)
        peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
    return dict(**info, seed=seed, size=size, method=method, curve=curve, positions=count * ROWS,
                steps=count * per_shard, batch=BATCH, tail=ROWS % BATCH, warmup=WARMUP,
                params=sum(p.numel() for p in model.parameters()), finite=True, peak_bytes=peak,
                loss=np.mean([r["mean_batch_loss"] for r in curve], axis=0).tolist(),
                update_s=sum(r["train_s"] for r in curve), elapsed_s=monotonic() - started)
