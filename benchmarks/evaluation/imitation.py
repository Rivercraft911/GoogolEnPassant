"""Do peer students better predict the other two players on a separate set of boards?"""

import argparse
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from gep.evaluation.evaluate import predict
from gep.training.peer import peer_target
from gep.play import load_player
from gep.training.core import digest, inputs, save_json

SEEDS = (401, 503, 607)


def measure(z, target):
    entropy = -(target * mx.log(mx.maximum(target, 1e-30))).sum(-1)
    kl = nn.losses.cross_entropy(z, target, reduction="none") - entropy
    return dict(kl=kl.mean().item(), agreement=int((z.argmax(1) == target.argmax(1)).sum().item()))


def imitation(runs, boards):
    data = inputs(boards)
    sources = {s: runs / f"base-{s}-q4.safetensors" for s in SEEDS}
    predictions = {s: predict(load_player(path), data)[0] for s, path in sources.items()}
    rows = []
    for seed in SEEDS:
        target = peer_target(*(z for s, z in predictions.items() if s != seed))
        player = load_player(sources[seed], peer=runs / "exchange" / f"peer-{seed}.safetensors")
        rows.append(dict(seed=seed, base=measure(predictions[seed], target),
                         student=measure(predict(player, data)[0], target)))
    return dict(n=len(data[0]), inputs=digest(boards), rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("boards", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new output file")
    save_json(args.out, imitation(args.runs, args.boards))
