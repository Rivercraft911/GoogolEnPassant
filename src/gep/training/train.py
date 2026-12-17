"""Train a policy and a value head from one or more supervised board archives."""
import argparse
from functools import partial
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from ..models.backbone import ReplyModel
from .core import digest, labeled, load_base, loss_fn, save_json, schedule


def train(data, start, seed, out, batch=256, rate=.0006, warmup=128):
    steps = len(data[0]) // batch
    if steps < 1 or len(data[0]) % batch:
        raise ValueError("Use a batch size that divides the number of positions")
    mx.random.seed(seed)
    order = np.random.default_rng(seed).permutation(len(data[0])).astype(np.int32)
    indices = mx.array(order.reshape(-1, batch))
    net = load_base(start) if start else ReplyModel()
    net.train()
    opt = optim.AdamW(learning_rate=schedule(steps, rate, warmup), weight_decay=.01)
    opt.init(net.trainable_parameters())
    state = [net.state, opt.state]
    mx.eval(state, indices)
    grad_fn = nn.value_and_grad(net, loss_fn)

    @partial(mx.compile, inputs=state, outputs=state)
    def step(*items):
        loss, grad = grad_fn(net, *items)
        grad, norm = optim.clip_grad_norm(grad, 1.)
        opt.update(net, grad)
        return mx.stack([loss, norm])

    trace, pending, files = [], [], {}
    start_time = time.monotonic()
    milestones = {max(1, steps * j // 4): j for j in range(1, 5)}
    for j in range(1, steps + 1):
        idx = indices[j - 1]
        val = step(*[item[idx] for item in data])
        mx.async_eval(val, state)
        pending.append(val)
        if j % 16 == 0 or j == 1 or j in milestones:
            vals = np.asarray(mx.stack(pending))
            pending.clear()
            if not np.isfinite(vals).all():
                raise FloatingPointError(f"Non-finite update {j}")
            if j % 128 == 0 or j in (1, 16, 64, steps):
                entry = dict(step=j, loss=float(vals[:, 0].mean()), lr=opt.learning_rate.item(),
                             sec=round(time.monotonic() - start_time, 3))
                print(seed, entry, flush=True)
                trace.append(entry)
        if j in milestones:
            path = out / f"base-{seed}-q{milestones[j]}.safetensors"
            tmp = path.with_suffix(".tmp.safetensors")
            net.save_weights(str(tmp))
            tmp.replace(path)
            files[path.name] = digest(path)
    return dict(seed=seed, rows=len(order), steps=steps, batch=batch, lr=rate, warmup=warmup,
                start=digest(start) if start else None, trace=trace, checkpoints=files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, nargs="+", required=True)
    p.add_argument("--start", type=Path, help="Optional ordinary checkpoint")
    p.add_argument("--seeds", type=int, nargs="+", default=[401, 503, 607])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--rate", type=float, default=.0006)
    p.add_argument("--warmup", type=int, default=128)
    args = p.parse_args()
    if not np.isfinite(args.rate) or min(args.rate, args.warmup, args.batch) <= 0:
        p.error("Expected a positive rate, warmup and batch size")
    if len(set(args.seeds)) != len(args.seeds):
        p.error("Expected distinct seeds")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(list(args.out.glob(f"base-{s}-*.safetensors")) for s in args.seeds):
        p.error("An output checkpoint exists. Use a new directory or seeds")
    hashes = [digest(path) for path in args.data]
    seen = set()
    shards = [labeled(path, seen=seen) for path in args.data]
    data = [mx.concatenate(group) for group in zip(*shards)]
    del shards, seen
    mx.eval(data)
    for seed in args.seeds:
        info = train(data, args.start, seed, args.out, args.batch, args.rate, args.warmup)
        save_json(args.out / f"{seed}.json", dict(info, sources=hashes))


if __name__ == "__main__":
    main()
