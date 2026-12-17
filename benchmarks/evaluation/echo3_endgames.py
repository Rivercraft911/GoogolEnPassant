"""Play Blunder and three Echo 3 policies on the same V46 diagnostic starts."""

import argparse
import json
from pathlib import Path
import random

import chess
import chess.syzygy
import numpy as np

from benchmarks.data.game_split import disjoint_rows
from benchmarks.evaluation.conversion import evaluate
from gep.board import encode_fen


GROUPS = [(kind, wdl) for kind in ("KNvKP", "KBPvK") for wdl in (2, 0)]


def sample_starts(positions, train_x, tablebase, *, per_group=32, seed=6001, exclude=()):
    """Sample distinct FENs without replacement and check their strata and split."""
    groups = {key: [] for key in GROUPS}
    seen = {}
    with positions.open() as stream:
        for line in stream:
            row = json.loads(line)
            fen, key = row["fen"], (row["kind"], row["wdl"])
            if key not in groups or seen.get(fen, key) != key:
                raise ValueError("Unexpected or conflicting diagnostic group")
            if fen not in seen:
                seen[fen] = key
                groups[key].append(fen)
    if exclude:
        previous = {"x": [encode_fen(fen)[0] for fen in exclude]}
        for key, pool in groups.items():
            mask = disjoint_rows(previous, {"x": [encode_fen(fen)[0] for fen in pool]})
            groups[key] = [fen for fen, keep in zip(pool, mask, strict=True) if keep]
    rng = random.Random(seed)
    fens = []
    for (kind, wdl), pool in groups.items():
        if not 1 <= per_group <= len(pool):
            raise ValueError(f"Invalid sample size for {kind} WDL {wdl}")
        for fen in rng.sample(pool, per_group):
            board = chess.Board(fen)
            material = chess.syzygy.normalize_tablename(chess.syzygy.calc_key(board))
            if (not board.is_valid() or board.fen() != fen or board.halfmove_clock
                    or board.outcome() or material != kind or tablebase.probe_wdl(board) != wdl):
                raise ValueError(f"Invalid diagnostic start or incorrect label for {fen}")
            fens.append(fen)
    sample_x = [encode_fen(fen)[0] for fen in fens]
    if not disjoint_rows({"x": train_x}, {"x": sample_x}).all():
        raise ValueError("Diagnostic start overlaps a training placement")
    return fens


def run(parent, runs, positions, tables, out, *, per_group=32, seed=6001, cap=200, exclude=None):
    from benchmarks.evaluation.family_eval import load_checkpoint
    from benchmarks.selfplay.echo3 import policy
    from benchmarks.selfplay.half_arena import choices
    from benchmarks.training.echo3 import load_student
    from gep.training.core import digest, save_json

    if out.exists() or cap < 1:
        raise ValueError("Choose a fresh output folder and positive ply cap")
    model, base = load_checkpoint(parent, expected="echo")
    parent_hash = base["weights_sha256"]
    train = runs / "train.npz"
    train_hash = digest(train)
    players = {"blunder": (lambda boards: list(choices(model, boards)), parent_hash)}
    games_hash = None
    for arm in ("recurrent", "reset", "shuffled"):
        path = runs / f"{arm}.safetensors"
        net, info = load_student(path)
        if (info["arm"] != arm or info["parent_sha256"] != parent_hash or info["train_sha256"] != train_hash
                or (games_hash is not None and info["games_sha256"] != games_hash)):
            raise ValueError(f"Mismatched arm, parent or training data for {arm}")
        games_hash = info["games_sha256"]
        players[arm] = policy(net), info["weights_sha256"]

    with chess.syzygy.open_tablebase(str(tables)) as tablebase:
        with np.load(train) as data:
            fens = sample_starts(positions, data["x"], tablebase, per_group=per_group, seed=seed,
                                 exclude=json.loads(exclude.read_text()) if exclude else ())
        out.mkdir(parents=True)
        save_json(out / "starts.json", fens)
        report = dict(seed=seed, per_group=per_group, cap=cap, groups=GROUPS,
                      positions_sha256=digest(positions), starts_sha256=digest(out / "starts.json"),
                      exclude_sha256=digest(exclude) if exclude else None,
                      train_sha256=train_hash, games_sha256=games_hash, results={})
        for name, (player, weights) in players.items():
            print(f"Playing {name} on {len(fens)} starts", flush=True)
            records = []
            result = evaluate(player, fens, tablebase, cap=cap, seed=seed, records=records)
            path = out / f"{name}.json"
            save_json(path, records)
            report["results"][name] = dict(weights_sha256=weights, records_sha256=digest(path), **result)
            print(name, json.dumps(result), flush=True)
        save_json(out / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "runs", "positions", "tables", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--seed", type=int, default=6001)
    parser.add_argument("--per-group", type=int, default=32)
    parser.add_argument("--cap", type=int, default=200)
    parser.add_argument("--exclude", type=Path, help="Prior starts.json to exclude under reflections")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
