"""Distill each frozen player's two peers on an input-only position pool.

Each atomic cache shard contains float32 policy logits and float16 board
features. Only the student's features feed the residual network. The two
teacher distributions are computed from uncompressed logits at temperature 1.
Rerunning with the same inputs resumes at shard and student boundaries.
"""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from ..data.prepare import validate_inputs
from ..models.latent import policy_from_features
from ..models.backbone import ReplyModel, count_params

BATCH = 256
SHARD = 8192
RATE = 0.0006


class PeerHead(nn.Module):
    """A candidate state rereads frozen square tokens with tied attention."""

    def __init__(self, rounds=2):
        super().__init__()
        if rounds not in (1, 2):
            raise ValueError("Expected one or two attention rounds")
        self.rounds = rounds
        self.move = nn.Linear(192, 96)
        self.kv = nn.Linear(96, 128)
        self.query = nn.Linear(96, 64)
        self.read = nn.Linear(160, 128)
        self.transition = nn.Linear(128, 96)
        self.norm = nn.LayerNorm(96)
        self.hidden = nn.Linear(96, 64)
        self.out = nn.Linear(64, 1, bias=False)
        self.out.weight = mx.zeros_like(self.out.weight)

    def __call__(self, x, moves, legal):
        x = mx.stop_gradient(x.astype(mx.float32))
        b, n, _ = moves.shape
        rows = mx.arange(b)[:, None]
        src, dst = (mx.where(legal, moves[:, :, j], 0) for j in (0, 1))
        h = nn.silu(self.move(mx.concatenate([x[rows, src], x[rows, dst]], axis=-1)))
        k, v = mx.split(self.kv(x), 2, axis=-1)
        k = k.reshape(b, 64, 2, 32).transpose(0, 2, 1, 3)
        v = v.reshape(b, 64, 2, 32).transpose(0, 2, 1, 3)
        for _ in range(self.rounds):
            q = self.query(h).reshape(b, n, 2, 32).transpose(0, 2, 1, 3)
            read = mx.fast.scaled_dot_product_attention(q, k, v, scale=32 ** -0.5)
            evidence = mx.concatenate([h, read.transpose(0, 2, 1, 3).reshape(b, n, 64)], -1)
            h = self.norm(h + self.transition(nn.silu(self.read(evidence))))
        return mx.where(legal, self.out(nn.silu(self.hidden(h))).squeeze(-1), 0.0)


class PeerPlayer(nn.Module):
    """One backbone pass. Only the legal policy logits receive a residual."""

    def __init__(self, base, head):
        super().__init__()
        self.base = base
        self.head = head

    def __call__(self, pieces, aux, moves, legal):
        x = self.base.features(pieces, aux)
        logits, value, reply = policy_from_features(self.base, x, moves, legal)
        return logits + self.head(x, moves, legal), value, reply


def peer_target(first, second):
    """Both arguments are legal-masked logits from the other frozen players."""
    return (mx.softmax(first, axis=-1) + mx.softmax(second, axis=-1)) * 0.5


def objective(head, x, moves, legal, logits, target):
    corrected = logits + head(x, moves, legal)
    return nn.losses.cross_entropy(corrected, target, reduction="mean")


def _digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _write(path, obj):
    tmp = path.with_suffix(".part.json")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _log(**items):
    print(json.dumps(items, allow_nan=False), flush=True)


def _load(path, limit):
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {"x", "aux", "m", "count", "fen"}:
            raise ValueError("Expected an input-only peer archive")
        x, aux, moves, count = [f[k][:limit] for k in ("x", "aux", "m", "count")]
    legal = validate_inputs(x, aux, moves, count)
    return [mx.array(a, dtype=mx.int32) for a in (x, aux, moves)] + [mx.array(legal)]


def _shard(cache, seed, start):
    return cache / f"{seed}-{start:07}.safetensors"


def _predict(cache, seed, path, data):
    base = ReplyModel()
    base.load_weights(str(path), strict=True)
    base.eval()
    mx.eval(base.parameters())

    @mx.compile
    def predict(pieces, aux, moves, legal):
        x = base.features(pieces, aux)
        logits, _, _ = policy_from_features(base, x, moves, legal)
        return x.astype(mx.float16), logits

    timer = time.monotonic()
    n = len(data[0])
    for start in range(0, n, SHARD):
        target = _shard(cache, seed, start)
        if target.exists():
            continue
        end = min(start + SHARD, n)
        batches = []
        for i in range(start, end, BATCH):
            pair = predict(*(a[i:min(i+BATCH, end)] for a in data))
            mx.async_eval(pair)
            batches.append(pair)
        x, logits = [mx.concatenate(parts) for parts in zip(*batches)]
        if not (mx.isfinite(x).all() & mx.isfinite(logits).all()).item():
            raise FloatingPointError(f"Nonfinite prediction at shard {start}")
        tmp = target.with_suffix(".part.safetensors")
        mx.save_safetensors(str(tmp), {"x": x, "logits": logits})
        tmp.replace(target)
        if end == n or end % (4 * SHARD) == 0 or not start:
            _log(stage="cache", seed=seed, rows=end, seconds=round(time.monotonic()-timer, 2))


def _fit(out, cache, seed, teachers, moves, legal):
    model = out / f"peer-{seed}.safetensors"
    report = out / f"peer-{seed}.json"
    if report.exists() and model.exists() and json.loads(report.read_text())["sha256"] == _digest(model):
        _log(stage="resume", seed=seed)
        return

    timer = time.monotonic()
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    n = len(moves)
    steps = (n + BATCH - 1) // BATCH
    warm = min(32, max(1, steps // 10))
    rate = optim.join_schedules([
        optim.linear_schedule(RATE / 10, RATE, warm),
        optim.cosine_decay(RATE, max(1, steps - warm), RATE / 10),
    ], [warm])
    head = PeerHead()
    opt = optim.AdamW(learning_rate=rate, weight_decay=0.01)
    opt.init(head.trainable_parameters())
    state = [head.state, opt.state]
    mx.eval(state)
    grad = nn.value_and_grad(head, objective)

    @partial(mx.compile, inputs=state, outputs=state)
    def step(*args):
        loss, grads = grad(head, *args)
        grads, norm = optim.clip_grad_norm(grads, 1.0)
        opt.update(head, grads)
        return mx.stack([loss, norm])

    trace = []
    seen = disagreements = 0
    sums = np.zeros(3, np.float64)
    # Each row appears once. This two-level shuffle bounds resident cache data.
    for j, start in enumerate(rng.permutation(np.arange(0, n, SHARD)).tolist(), 1):
        end = min(n, start + SHARD)
        size = end - start
        own = mx.load(str(_shard(cache, seed, start)))
        a, b = [mx.load(str(_shard(cache, t, start)))["logits"] for t in teachers]
        target = peer_target(a, b)
        base_loss = nn.losses.cross_entropy(own["logits"], target, reduction="mean")
        entropy = -(target * mx.log(mx.maximum(target, 1e-30))).sum(-1).mean()
        different = (a.argmax(-1) != b.argmax(-1)).sum()
        mx.eval(target, base_loss, entropy, different)
        order = mx.array(rng.permutation(size).astype(np.int32))
        inputs = [own["x"], moves[start:end], legal[start:end], own["logits"], target]
        history = []
        for i in range(0, size, BATCH):
            idx = order[i:i+BATCH]
            result = step(*(a[idx] for a in inputs))
            mx.async_eval(result, state)
            history.append(result)
        metrics = np.asarray(mx.stack(history))
        if not np.isfinite(metrics).all():
            raise FloatingPointError(f"Nonfinite training metric at shard {start}")
        loss = np.average(metrics[:, 0], weights=np.minimum(BATCH, size - np.arange(0, size, BATCH)))
        seen += size
        disagreements += different.item()
        sums += size * np.array([loss, base_loss.item(), entropy.item()])
        if j == 1 or j % 4 == 0 or seen == n:
            record = dict(rows=seen, loss=round(float(loss), 6),
                          base_loss=round(base_loss.item(), 6),
                          seconds=round(time.monotonic() - timer, 2))
            trace.append(record)
            _log(stage="fit", seed=seed, **record)

    tmp = model.with_suffix(".part.safetensors")
    head.save_weights(str(tmp))
    tmp.replace(model)
    loss, base_loss, entropy = (sums / seen).tolist()
    stats = dict(seed=seed, teachers=teachers, parameters=count_params(head), rounds=head.rounds,
                 rows=seen, steps=steps, batch=BATCH, peak_lr=RATE, warmup=warm,
                 teacher_top1_disagreements=disagreements, teacher_disagreement_rate=disagreements/seen,
                 online_cross_entropy=loss, base_cross_entropy=base_loss, target_entropy=entropy,
                 sha256=_digest(model))
    _write(report, dict(**stats, trace=trace))
    _log(stage="complete", **stats)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--bases", required=True, nargs=3, type=Path)
    parser.add_argument("--seeds", type=int, nargs=3, default=[401, 503, 607])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit", type=int, help="Use only this many initial rows for a smoke run")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != 3 or (args.limit is not None and args.limit < 1):
        parser.error("Use three distinct seeds and a positive limit")
    data = _load(args.data, args.limit)
    manifest = dict(version=1, data=_digest(args.data), seeds=args.seeds,
                    bases=[_digest(p) for p in args.bases], rows=len(data[0]),
                    shard=SHARD, batch=BATCH, peak_lr=RATE)
    if len(set(manifest["bases"])) != 3:
        parser.error("Provide three distinct teacher checkpoints")
    out = args.out
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    run = out / "peer-run.json"
    if run.exists():
        if json.loads(run.read_text()) != manifest:
            parser.error("Different peer inputs or configuration. Use a separate output directory")
    elif any(cache.iterdir()) or any(out.glob("peer-*.safetensors")):
        parser.error("Existing peer files lack a matching run manifest")
    else:
        _write(run, manifest)
    for seed, path in zip(args.seeds, args.bases):
        _predict(cache, seed, path, data)
    for seed in args.seeds:
        _fit(out, cache, seed, [other for other in args.seeds if other != seed], *data[2:])


if __name__ == "__main__":
    main()
