"""Prepare two-ply targets from saved continuations. No fitting or new games."""

import argparse
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from benchmarks.data.game_split import _placement
from benchmarks.data.rev2_bundle import BOOKS
from benchmarks.data.rev2_cache import blocked, check
from benchmarks.data.rev2_sprint import keys
from benchmarks.data.rev2_steps import load, push, replay_root
from benchmarks.evaluation.family_eval import load_checkpoint
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.models.rev2 import build
from gep.board import encode_fen


def after_reply(root, proposal, line, expected):
    """Terminal scores are from the root mover's perspective, even at ply one."""
    moves = line["moves"]
    if not moves or moves[0] != proposal:
        raise ValueError("Incorrect forced move")
    board = root.copy()
    for i, move in enumerate(moves[:2], 1):
        outcome = push(board, move)
        if outcome:
            points = .5 if outcome.winner is None else float(outcome.winner == root.turn)
            if (len(moves) != i or outcome.result() != line["result"]
                    or outcome.termination.name != line["reason"] or not (expected == points).all()):
                raise ValueError("Inconsistent terminal branch")
            return None, points
    if len(moves) <= 2 or board.turn != root.turn:
        raise ValueError("Incomplete reply")
    x, c, e, _ = encode_fen(board.fen())
    return (x, (c, e)), None


def replay(path, deny, guard):
    meta, data, games = load(path)
    shape = (len(games), 2, 2)
    x = np.zeros((*shape, 64), np.uint8)
    aux = np.zeros((*shape, 2), np.uint8)
    live = np.zeros(shape, bool)
    points = np.zeros(shape, np.float32)
    retained = np.ones(len(games), bool)
    seen = set()
    for i, game in enumerate(games):
        guard()
        board = replay_root(i, game, data)
        family = {_placement(data[k][i]) for k in ("opening_x", "x")}
        for a, r in np.ndindex(2, 2):
            index = i, a, r
            state, result = after_reply(board, game["moves"][a], game["branches"][a][r], data["scores"][index])
            if state is not None:
                live[index] = True
                x[index], aux[index] = state
                family.add(_placement(x[index]))
            else:
                points[index] = result
        if family & deny:
            retained[i] = False
        else:
            seen.update(family)
    if not retained.any():
        raise ValueError("No disjoint future supervision")
    record = dict(source=digest(path / "manifest.json"), excluded=int((~retained).sum()),
                  rows=int(retained.sum()), terminal_branches=int((~live[retained]).sum()))
    data = {k: v[retained] for k, v in data.items()}
    return data, (x[retained], aux[retained], live[retained], points[retained]), seen, meta, record


def encode(model, x, aux, guard):
    """Return the frozen 32-dimensional value activation and expected points."""
    features, scores = [], []
    for start in range(0, len(x), 128):
        guard()
        s = slice(start, start + 128)
        board = model.features(mx.array(x[s], mx.int32), mx.array(aux[s], mx.int32))
        h = nn.gelu(model.v2(nn.gelu(model.v1(board)).reshape(len(board), -1)))
        value = mx.sigmoid(model.v3(h)).squeeze(-1)
        mx.eval(h, value)
        features.append(np.asarray(h))
        scores.append(np.asarray(value))
    return np.concatenate(features), np.concatenate(scores)


def targets(net, data, states, guard, *, verify_blunder=False):
    x, aux, live, result = states
    current, value = encode(net, data["x"], data["aux"], guard)
    future = np.zeros((*live.shape, 32), np.float32)
    points = result.copy()
    if live.any():
        future[live], points[live] = encode(net, x[live], aux[live], guard)
    direction = np.asarray(net.v3.weight[0])
    direction = direction / np.linalg.norm(direction)
    change = future - current[:, None, None, :]
    remaining = change - (change @ direction)[..., None] * direction
    count = live.sum(2)
    vector = (remaining * live[..., None]).sum(2) / np.maximum(1, count[..., None])
    scalar = points.mean(2) - value[:, None]
    if verify_blunder:
        # Original rollouts used Blunder for the mover, against either rival.
        np.testing.assert_allclose(points, data["scores"][..., 0], rtol=0, atol=1e-5)
    if not np.isfinite(vector).all() or not np.isfinite(scalar).all():
        raise ValueError("Nonfinite forecast")
    return dict(scalar=scalar, vector=vector.astype(np.float32), live_count=count.astype(np.int32))


def prepare(work, release, size, out, guard=lambda: None):
    guard()
    path = release / f"{size}.safetensors"
    _, parent = load_checkpoint(path, expected="echo" if size == "blunder" else "book_echo")
    net = build(size, "echo")
    net.load_weights(str(path), strict=True)
    net.eval()
    deny = blocked(work)
    folder = work / "v62/openings"
    for name, info in read(check(folder / "manifest.json", BOOKS))["books"].items():
        for line in read(check(folder / (name + ".json"), info["sha256"])):
            deny.update(keys(line)[1:])
    out.mkdir(exist_ok=True, parents=True)
    records = {}
    seeds = set()
    for split in ("dev", "train"):
        # Reserve whole held-out roots, ten-ply branches and live futures first.
        source = work / f"v61/data/pair{split}"
        data, states, seen, meta, note = replay(source, deny, guard)
        if meta["models"][size] != parent or meta["seed"] in seeds:
            raise ValueError("Wrong frozen player or overlapping game seed")
        seeds.add(meta["seed"])
        deny.update(seen)
        values = targets(net, data, states, guard, verify_blunder=size == "blunder")
        file = out / (split + ".npz")
        tmp = out / (split + ".tmp.npz")
        np.savez(tmp, **data, **values)
        if file.exists() and digest(tmp) != digest(file):
            raise ValueError("Existing feature targets differ")
        tmp.replace(file)
        records[split] = dict(**note, sha256=digest(file))
        print(split, records[split], flush=True)
    save(out / "manifest.json", dict(version=1, size=size, parent=parent, books=BOOKS, panels=records))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "release", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--size", choices=("blunder", "book"), required=True)
    args = p.parse_args()
    mx.set_default_device(mx.cpu)

    def guard():
        if any(f.exists() for f in (args.out / "STOP", args.work / "v63/control/STOP",
                                     args.work / "v27/control/STOP")):
            raise InterruptedError("Stop requested")
    prepare(**vars(args), guard=guard)


if __name__ == "__main__":
    main()
