"""Check frozen and updated policies on the same post-promotion development decisions."""
import argparse
from collections import Counter
from pathlib import Path

import chess
import chess.syzygy
import numpy as np

from benchmarks.data.finish_positions import finish_labels, key
from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.family_eval import load_checkpoint
from benchmarks.evaluation.rev2_matches import read, save
from benchmarks.selfplay.rev2_pairs import inputs
from benchmarks.training.finish_replay import ARMS, RELEASES
from benchmarks.training.rev2_adapt import predict
from gep.training.core import digest


def panel(finish, tables):
    data = finish / "data"
    spec = read(data / "manifest.json")
    training = {key(chess.Board(r["fen"])) for r in read(check(data / "train.json", spec["train"]))}
    starts = read(check(data / "starts.json", spec["starts"]))
    seen = set()
    cases = []
    for name, (_, stamp) in RELEASES.items():
        parent = read(finish / f"grade-{name}/parent.json")
        if parent["protocol"]["weights"] != stamp:
            raise ValueError("Wrong parent trajectories")
        for i, (game, start) in enumerate(zip(parent["games"], starts, strict=True)):
            if (game["fen"], game["wdl"]) != (start["fen"], start["wdl"]):
                raise ValueError("Unmatched start")
            if game["wdl"] != 2:
                continue
            b = chess.Board(game["fen"])
            attacker, promoted = b.turn, False
            for uci in game["line"]:
                move = b.parse_uci(uci)
                if b.turn == attacker:
                    if promoted:
                        k = key(b)
                        if k not in seen and k not in training:
                            seen.add(k)
                            # Probe the same chess placement with fresh clocks for every model.
                            root = b.copy(stack=False)
                            root.halfmove_clock = 0
                            if info := finish_labels(root, tables):
                                cases.append(dict(fen=root.fen(), start=i, source=name, **info))
                    promoted |= move.promotion == chess.QUEEN
                b.push(move)
    return cases


def score(path, cases, inputs_, slots):
    model, identity = load_checkpoint(path)
    z = predict(model, inputs_, batch=32).astype(np.float64)
    masses = np.exp(z - z.max(axis=1, keepdims=True))
    masses /= masses.sum(axis=1, keepdims=True)
    out = []
    for i, case in enumerate(cases):
        actions = [move.uci() for _, move in slots[i]]
        choice = actions[z[i].argmax()]
        target, stale = set(case["target"]), set(case["stale"])
        out.append(dict(move=choice, correct=choice in target, stale=choice in stale,
                        target_p=sum(masses[i, j] for j, m in enumerate(actions) if m in target),
                        stale_p=sum(masses[i, j] for j, m in enumerate(actions) if m in stale)))
    return dict(weights=identity["weights_sha256"], decisions=out)


def terminations(folder):
    result = {}
    for name in ("parent", *(f"{arm}-{s}" for arm in ARMS for s in (6311, 6312))):
        data = read(folder / f"{name}.json")
        result[name] = dict(Counter(g["reason"] for g in data["games"] if g["wdl"] == 2))
    return result


def run(work, out):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    finish = work / "v63/finish"
    tabledir = work / "v46/tables"
    manifest = read(finish / "data/manifest.json")
    for name, sha in manifest["table_sha256"].items():
        check(tabledir / name, sha)
    with chess.syzygy.open_tablebase(str(tabledir)) as tb:
        cases = panel(finish, tb)
    boards = [chess.Board(c["fen"]) for c in cases]
    data, slots = inputs(boards)
    summary = {}
    raw = {}
    for size, (_, stamp) in RELEASES.items():
        summary[size], raw[size] = {}, {}
        paths = {"parent": check(work.parent / f"releases/v1.0.0/{size}.safetensors", stamp)}
        for arm in ARMS:
            for seed in (6311, 6312):
                tag = f"{arm}-{seed}"
                paths[tag] = finish / f"runs/{size}-{tag}/model.safetensors"
        for tag, path in paths.items():
            result = score(path, cases, data, slots)
            raw[size][tag] = result
            pop = {}
            for kind in ("mate", "trap"):
                pairs = [(c, d) for c, d in zip(cases, result["decisions"], strict=True) if c["kind"] == kind]
                pop[kind] = dict(boards=len(pairs), starts=len({c["start"] for c, _ in pairs}),
                                 correct=sum(d["correct"] for _, d in pairs),
                                 stale=sum(d["stale"] for _, d in pairs),
                                 mean_target_p=float(np.mean([d["target_p"] for _, d in pairs])))
            summary[size][tag] = pop
    out.parent.mkdir(parents=True, exist_ok=True)
    save(out, dict(script=digest(Path(__file__)), data=digest(finish / "data/manifest.json"), cases=cases,
                   rows=raw, summary=summary, won_start_finishes={
                       size: terminations(finish / f"grade-{size}") for size in RELEASES}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(**vars(p.parse_args()))
