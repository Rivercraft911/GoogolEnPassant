"""Single-shard timing study of complete CUDA graph replay. No production checkpoints."""

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


def as_tensors(data, device):
    items = list(data)
    if len(items) != 6 or len({len(t) for t in items}) != 1:
        raise ValueError("Expected a single complete dataset")
    return [torch.as_tensor(t, device=device, dtype=dtype) for t, dtype in zip(items, (
        torch.long, torch.long, torch.long, torch.bool, torch.float32, torch.float32), strict=True)]


def update(model, optimizer, data, indices):
    """All inputs and optimizer scalars live on the device, including step and learning rates."""
    model.zero_grad(set_to_none=True)
    x, aux, moves, legal, policy, value = [torch.index_select(t, 0, indices) for t in data]
    logits, v = model(x, aux, moves, legal)[:2]
    p_loss = (torch.logsumexp(logits, dim=-1) - (policy * logits).sum(-1)).mean()
    v_loss = torch.nn.functional.binary_cross_entropy_with_logits(v, value)
    (p_loss + .5 * v_loss).backward()
    optimizer.step()
    return torch.stack((p_loss.detach(), v_loss.detach()))


def run(model, opt, data, order, batch, check, *, replay=None):
    """Always consume the final short batch eagerly. Keep every step loss."""
    if order.ndim != 1 or not len(order) or batch < 1 or len(data[0]) != len(order):
        raise ValueError("Expected a complete ordering")
    values = torch.empty(((len(order) + batch - 1) // batch, 2), device=order.device)
    n = 0
    for i, ids in enumerate(order.split(batch)):
        value = replay(ids) if replay is not None and ids.numel() == batch else update(model, opt, data, ids)
        values[i].copy_(value)
        n += len(ids)
        if (i + 1) % 32 == 0 or n == len(order):
            block = values[i // 32 * 32:i + 1]
            if not torch.isfinite(block).all().item():
                raise ArithmeticError("Nonfinite update")
            check()
    if int(opt.step_number.item()) != len(values) or n != len(order):
        raise ValueError("Wrong number of optimizer updates")
    return values.cpu().numpy()


def capture(model, opt, data, order, batch, reset):
    """Capture gather through optimizer. Prove three replays work after an in-place reset."""
    if not order.is_cuda or len(order) < batch * 3:
        raise ValueError("Capture requires a CUDA shard")
    batches = order[:batch * 3].split(batch)
    static = batches[0].clone()
    start = time.monotonic()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            update(model, opt, data, static)
        reset()
        eager = torch.stack([update(model, opt, data, ids) for ids in batches])
        after = {k: w.detach().clone() for k, w in model.named_parameters()}
        reset()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    model.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph, stream=stream):
        loss = update(model, opt, data, static)

    def replay(indices):
        static.copy_(indices)
        graph.replay()
        return loss

    reset()
    check = torch.stack([replay(ids).clone() for ids in batches])
    if opt.step_number.item() != len(batches):
        raise ValueError("Optimizer counter is not replayable")
    torch.testing.assert_close(check, eager, rtol=.002, atol=.003)
    delta = torch.stack([(p.detach() - after[k]).abs().max() for k, p in model.named_parameters()]).max().item()
    if not 0 <= delta < .01:
        raise ValueError(f"Captured optimizer diverged: {delta}")
    reset()
    torch.cuda.synchronize()
    return replay, dict(capture_s=time.monotonic() - start, initial_losses=check.tolist(),
                        max_loss_error=(eager - check).abs().max().item(), max_weight_error=delta)


def train(root, size, seed, train, dev, check):
    from safetensors.torch import load_file, save_file
    from benchmarks.models.rev2_torch import Echo
    from benchmarks.training.rev2_torch_optimizer import Optimizer

    torch.cuda.reset_peak_memory_stats()
    order = np.random.default_rng([seed, 0]).permutation(500_000).astype(np.int32)
    order = torch.from_numpy(order).long().cuda()
    initial = load_file(str(root / f"init-{size}.safetensors"), device="cuda:0")
    model = Echo(size=size, precision="bf16").cuda()
    model.load_state_dict(initial, strict=True)
    opt = Optimizer(model, 977, warmup=256)

    def reset():
        model.load_state_dict(initial, strict=True)
        model.zero_grad(set_to_none=True)
        opt.reset()

    model.train()
    replay, info = capture(model, opt, train, order, 512, reset)
    check()
    torch.cuda.synchronize()
    start = time.monotonic()
    losses = run(model, opt, train, order, 512, check, replay=replay)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    np.testing.assert_allclose(losses[:3], info["initial_losses"], rtol=.002, atol=.003)
    if losses.shape != (977, 2):
        raise ValueError("Expected a complete 500K shard")
    with torch.no_grad():
        params = [p.detach() for p in model.parameters()]
        slots = [t for state in opt.state.values() for t in state.values()]
        if not torch.stack([torch.isfinite(t).all() for t in params + slots]).all().item():
            raise ArithmeticError("Invalid final state")
        target = root / f"torch-{size}.safetensors"
        save_file(model.state_dict(), str(target))
        reference = Echo(size=size, precision="fp32").cuda().eval()
        reference.load_state_dict(model.state_dict(), strict=True)
        logits, values = [], []
        for start in range(0, len(dev[0]), 256):
            y, v = reference(*(d[start:start + 256] for d in dev[:4]))[:2]
            logits.append(y)
            values.append(v)
        np.savez(root / f"torch-{size}.npz", logits=torch.cat(logits).cpu().numpy(),
                 value=torch.cat(values).cpu().numpy())
    return dict(**info, seed=seed, size=size, steps=len(losses), positions=len(order), batch=512, tail=288,
                update_s=elapsed, params=sum(p.numel() for p in params), loss=losses.mean(0).tolist(),
                peak_bytes=torch.cuda.max_memory_allocated())


def main(root):
    started = time.monotonic()
    job = json.loads((root / "torch.json").read_text())
    if torch.cuda.device_count() != 1 or job["gpu"].rstrip("!").split("-")[0] not in torch.cuda.get_device_name():
        raise ValueError("Expected one matching NVIDIA GPU")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    def check():
        if not 0 < job["until"] - time.time() <= 600:
            raise TimeoutError("Probe window closed")

    def load(name):
        with np.load(root / (name + ".npz"), allow_pickle=False) as f:
            return as_tensors([f[f"arr_{i}"] for i in range(6)], "cuda")

    check()
    train_data, dev_data = load("train-input"), load("dev-input")
    torch.cuda.synchronize()
    result = dict(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
                  input_s=time.monotonic() - started, fits={})
    for size in job["sizes"]:
        check()
        start = time.monotonic()
        info = train(root, size, job["seed"], train_data, dev_data, check)
        info.update(elapsed_s=time.monotonic() - start)
        print("Graph replay", size, info, flush=True)
        result["fits"][size] = info
    result["elapsed_s"] = time.monotonic() - started
    (root / "torch-result.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
