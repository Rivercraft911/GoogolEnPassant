"""Compare rewarding the total probability of preserving WDL with uniform imitation."""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import chess
import mlx.core as mx
import mlx.nn as nn
import numpy as np

from benchmarks.data.game_split import _placement
from benchmarks.evaluation.family_eval import load_checkpoint
from benchmarks.training.rev2 import checked, fingerprint, read
from benchmarks.training.rev2_adapt import clone, predict, update
from gep.board import encode_fen, legal_moves
from gep.training.core import digest, save_json


PARENT = "e8350fd38ca6ab681b063b73d93a79d203831cb43d241a40d3c8849853476392"
METADATA = "d52c01a33f462603b8fde464544acb02af9f399fe49b13b08322309ccd499241"
CANDIDATE = "7738b50159a36a7672fe9bec4509c368e709c12f09703354641279b5ac56768f"
ARMS = ("mass", "uniform")
BATCH, RATE = 128, 3e-5


def exclusions(paths):
    blocked = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            x = archive["x"]
            if (x.ndim != 2 or x.shape[1] != 64 or x.dtype.kind not in "ui"
                    or (x < 0).any() or (x > 12).any()):
                raise ValueError(f"Invalid placements in {path}")
            blocked.update(map(_placement, x))
    return blocked


def encode(rows, blocked):
    """Align mover WDL labels by UCI before assigning the release model's slots."""
    records = []
    for index, row in enumerate(rows):
        board = chess.Board(row["fen"])
        x, castle, ep, flip = encode_fen(board.fen())
        actions = row["actions"]
        moves = legal_moves(board, flip)
        if (not board.is_valid() or len(moves) < 2
                or {m.uci() for _, m in moves} != set(actions)):
            raise ValueError(f"Legal moves disagree at row {index}")
        labels = [actions[m.uci()] for _, m in moves]
        if (any(type(v) is not int or v not in (-2, 0, 2) for v in labels)
                or max(labels) != row["wdl"]):
            raise ValueError(f"Invalid WDL at row {index}")
        if _placement(x) not in blocked:
            records.append((index, x, (castle, ep), [k for k, _ in moves],
                            [v == row["wdl"] for v in labels]))
    if not records:
        raise ValueError("No candidate roots remain")
    ids, x, aux, moves, targets = zip(*records, strict=True)
    width = max(map(len, moves))
    m = np.zeros((len(x), width, 2), dtype=np.int32)
    good = np.zeros(m.shape[:2], dtype=bool)
    for i, (keys, keep) in enumerate(zip(moves, targets, strict=True)):
        m[i, :len(keys)] = [divmod(k, 64) for k in keys]
        good[i, :len(keys)] = keep
    legal = np.arange(width) < np.array(list(map(len, moves)))[:, None]
    return dict(x=np.asarray(x, np.int32), aux=np.asarray(aux, np.int32), m=m, legal=legal,
                good=good, row=np.asarray(ids, np.int32))


def loss(logits, legal, good, prior, arm):
    """Minimize the selected policy loss plus KL(parent || student) over all legal moves."""
    z = mx.where(legal, logits, -1e9)
    logp = nn.log_softmax(z, axis=-1)
    ref = nn.log_softmax(mx.where(legal, prior, -1e9), axis=-1)
    kl = (mx.exp(ref) * (ref - logp)).sum(-1).mean()
    if arm == "mass":
        policy = -mx.logsumexp(mx.where(good, logp, -1e9), axis=-1).mean()
    elif arm == "uniform":
        policy = -(mx.where(good, logp, 0.).sum(-1) / good.sum(-1)).mean()
    else:
        raise ValueError(f"Unknown arm {arm}")
    return policy + kl, mx.stack([policy, kl])


def adapt(net, data, prior, order, arm, *, batch=BATCH, check=lambda: None):
    def objective(net, x, aux, m, legal, good, old):
        return loss(net(x, aux, m, legal)[0], legal, good, old, arm)

    return update(net, data, [data["good"], prior], objective, order,
                  batch=batch, rate=RATE, check=check)


def run(parent, candidate, out, seeds, exclude, device, check):
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct nonnegative seeds")
    check()
    checked(parent, PARENT)
    checked(parent.with_suffix(".json"), METADATA)
    checked(candidate, CANDIDATE)
    _, base = load_checkpoint(parent, expected="echo")
    hashes = [digest(path) for path in exclude]
    blocked = exclusions(exclude)
    with candidate.open() as stream:
        data = encode(map(json.loads, stream), blocked)
    n = len(data["x"])
    frozen = clone(parent)
    start = monotonic()
    prior = predict(frozen, data, batch=BATCH, check=check)
    prior_s = monotonic() - start
    print(f"Prepared {n} candidate roots in {prior_s:.2f}s of parent inference", flush=True)
    for seed in seeds:
        order = np.random.default_rng(seed).permutation(n).astype(np.int32)
        for arm in ARMS:
            check()
            dest = out / f"blunder-{arm}-{seed}"
            dest.mkdir(parents=True, exist_ok=True)
            path = dest / "model.safetensors"
            record = path.with_suffix(".json")
            spec = dict(inference="rev2", size="blunder", variant="echo", passes=2,
                        params=base["params"], parent=base, positions=n, arm=arm,
                        seed=seed, batch=BATCH, rate=RATE, optimizer="adam", precision="fp32",
                        kl_weight=1., device=device, mlx=mx.__version__, train_sha256=CANDIDATE,
                        exclude_sha256=hashes, script_sha256=digest(__file__),
                        rows_sha256=hashlib.sha256(data["row"].tobytes()).hexdigest(),
                        order=hashlib.sha256(order.tobytes()).hexdigest())
            if record.exists():
                old = read(record)
                if any(old.get(k) != v for k, v in spec.items()):
                    raise ValueError("Different endgame trial")
                checked(path, old["weights_sha256"])
                continue
            net = clone(checked(parent, PARENT))
            info = adapt(net, data, prior, order, arm, check=check)
            check()
            net.save_weights(str(path))
            if fingerprint(clone(path).parameters()) != fingerprint(net.parameters()):
                raise ValueError("Reload changed weights")
            save_json(record, dict(**spec, **info, prior_s=prior_s, weights_sha256=digest(path)))
            print(dest, info, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "candidate", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "gpu"), required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--exclude", type=Path, action="append", default=[])
    p.add_argument("--stop", type=Path, action="append", default=[])
    args = vars(p.parse_args())
    stops = [args["out"] / "STOP", *args.pop("stop")]

    def check():
        if any(path.exists() for path in stops):
            raise SystemExit("Stop requested")

    mx.set_default_device(mx.cpu if args["device"] == "cpu" else mx.gpu)
    run(**args, check=check)


if __name__ == "__main__":
    main()
