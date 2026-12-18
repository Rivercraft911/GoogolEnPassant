"""Optional, CPU-only policy updates on post-promotion decisions and ordinary replay."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import chess
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.family_eval import load_checkpoint
from benchmarks.training.rev2_adapt import predict, update
from gep.board import encode_fen, legal_moves
from gep.data.prepare import WIDTH, validate_inputs
from gep.training.core import digest, save_json


ARMS = ("ordinary", "shuffled", "finish")
RELEASES = {
    "blunder": ("echo", "e8350fd38ca6ab681b063b73d93a79d203831cb43d241a40d3c8849853476392"),
    "book": ("book_echo", "c6f2511e1e8b0c2a0b5957910d1007267db784fe65aa00534f59460efce30a0b"),
}
ARCHIVE = "cc4acf9d87185e990bf66377f1a2a9d937636255ae45f5e02eb1823535322d0f"
BATCH, RATE = 32, 3e-5


def read(path):
    return json.loads(path.read_text())


def endings(rows):
    n = len(rows)
    m = np.zeros((n, WIDTH, 2), np.uint8)
    good = np.zeros((n, WIDTH), bool)
    x, aux, count = [], [], []
    for i, row in enumerate(rows):
        b = chess.Board(row["fen"])
        pieces, rights, ep, flip = encode_fen(b.fen())
        moves = legal_moves(b, flip)
        if len(moves) > WIDTH or not b.is_valid():
            raise ValueError("Invalid ending")
        x.append(pieces)
        aux.append((rights, ep))
        count.append(len(moves))
        targets = set(row["target"])
        for j, (idx, move) in enumerate(moves):
            m[i, j] = divmod(idx, 64)
            good[i, j] = move.uci() in targets
        if not 0 < len(targets) == good[i].sum() < len(moves):
            raise ValueError("Empty, illegal or uninformative target set")
    x, aux, count = (np.asarray(a, np.uint8) for a in (x, aux, count))
    legal = validate_inputs(x, aux, m, count, minimum=2)
    return dict(x=x, aux=aux, m=m, legal=legal, good=good,
                policy=np.zeros_like(good, np.float32), finish=np.ones(n, bool))


def replay(path, n):
    """Use an already screened archive shard. Larger material keeps both sets disjoint."""
    with np.load(check(path, ARCHIVE), allow_pickle=False) as f:
        x = f["x"]
        ids = np.flatnonzero(np.count_nonzero(x, axis=1) > 4)[:n]
        if len(ids) != n:
            raise ValueError("Not enough ordinary rows")
        x = x[ids]
        aux, m, count, s = (f[k][ids] for k in ("aux", "m", "count", "score"))
    legal = validate_inputs(x, aux, m, count, minimum=2)
    known = s >= 0
    if (not np.isfinite(s).all() or (s > 1).any() or (s[~known] != -1).any() or
            (known & ~legal).any() or not known.any(1).all()):
        raise ValueError("Invalid archive probabilities")
    target = np.where(known, np.exp((s - s.max(1, keepdims=True)) / .02), 0.)
    target /= target.sum(1, keepdims=True)
    return dict(x=x, aux=aux, m=m, legal=legal, good=legal, policy=target, finish=np.zeros(n, bool))


def shuffle(legal, good, seed):
    out = np.zeros_like(good)
    rng = np.random.default_rng(seed)
    for i, mask in enumerate(legal):
        out[i, mask] = rng.permutation(good[i, mask])
    return out


def order(n, seed):
    """Exactly seven ordinary positions per experimental slot in every batch."""
    rng = np.random.default_rng(seed)
    first = rng.permutation(7*n).reshape(n, 7)
    last = (7*n + rng.permutation(n))[:, None]
    return np.column_stack((first, last)).ravel()


def objective(net, x, aux, m, legal, good, policy, fin, prior):
    import mlx.core as mx
    import mlx.nn as nn
    z = nn.log_softmax(mx.where(legal, net(x, aux, m, legal)[0], -1e9), axis=-1)
    ref = nn.log_softmax(mx.where(legal, prior, -1e9), axis=-1)
    kl = (mx.exp(ref) * (ref - z)).sum(-1).mean()
    exact = -mx.logsumexp(mx.where(good, z, -1e9), axis=-1)
    archive = -(policy * z).sum(-1)
    loss = mx.where(fin, exact, archive).mean()
    return loss + kl, mx.stack([loss, kl])


def fit(work, data, out, size, seeds):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    parent = work.parent / "releases/v1.0.0" / (size + ".safetensors")
    name, stamp = RELEASES[size]
    base, meta = load_checkpoint(check(parent, stamp), expected=name)
    spec = read(data / "manifest.json")
    synth = endings(read(check(data / "train.json", spec["train"])))
    n = len(synth["x"])
    ordinary = replay(work / "v61/data/shard00.npz", 8*n)
    out.mkdir(parents=True, exist_ok=True)

    def guard():
        if (out / "STOP").exists():
            raise SystemExit("Finish experiment stopped")

    guard()
    ordinary_prior = predict(base, ordinary, batch=BATCH, check=guard)
    finish_prior = predict(base, synth, batch=BATCH, check=guard)
    mixed_prior = np.concatenate((ordinary_prior[:7*n], finish_prior))
    mixed = {k: np.concatenate((ordinary[k][:7*n], v)) for k, v in synth.items()}
    for seed in seeds:
        schedule = order(n, seed)
        for arm in ARMS:
            guard()
            dest = out / f"{size}-{arm}-{seed}"
            config = dict(arm=arm, seed=seed, archive_sha256=ARCHIVE, finish_sha256=spec["train"],
                          parent=meta, script_sha256=digest(__file__), mlx=mx.__version__,
                          device="cpu", batch=BATCH, rate=RATE, kl_weight=1.,
                          order_sha256=hashlib.sha256(schedule.tobytes()).hexdigest(),
                          positions=len(schedule), ordinary_rows=n*(8 if arm == "ordinary" else 7))
            if dest.exists():
                old = read(dest / "model.json")
                if any(old.get(k) != v for k, v in config.items()):
                    raise ValueError(f"Different experiment at {dest}")
                check(dest / "model.safetensors", old["weights_sha256"])
                continue
            inputs = ordinary if arm == "ordinary" else mixed
            good = inputs["good"]
            if arm == "shuffled":
                good = np.concatenate((ordinary["good"][:7*n], shuffle(synth["legal"], synth["good"], seed)))
            prior = ordinary_prior if arm == "ordinary" else mixed_prior
            extra = [good, inputs["policy"], inputs["finish"], prior]
            net, _ = load_checkpoint(parent, expected=name)
            result = update(net, inputs, extra, objective, schedule, batch=BATCH, rate=RATE, check=guard)
            with TemporaryDirectory(dir=out) as tmp:
                stage = Path(tmp) / "export"
                stage.mkdir()
                path = stage / "model.safetensors"
                net.save_weights(str(path))
                save_json(stage / "model.json", dict(**config, **result, inference=name,
                          params=meta["params"], weights_sha256=digest(path)))
                load_checkpoint(path, expected=name)
                stage.rename(dest)
            print(dest, result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "data", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--size", choices=tuple(RELEASES), required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[6311, 6312])
    p.add_argument("--execute", action="store_true", help="Perform the CPU fits")
    a = p.parse_args()
    if min(a.seeds) < 0 or len(set(a.seeds)) != len(a.seeds):
        p.error("Expected distinct nonnegative seeds")
    if a.execute:
        fit(a.work, a.data, a.out, a.size, a.seeds)
    else:
        n = len(read(a.data / "train.json"))
        print(f"{a.size}: {len(a.seeds)*len(ARMS)} CPU fits, {8*n} visits per fit. Add --execute to run.")


if __name__ == "__main__":
    main()
