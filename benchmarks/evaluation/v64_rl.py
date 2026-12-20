"""Greedy, paired development matches, public puzzles and V60 extra endings for Book RL."""
import argparse
from pathlib import Path
from time import monotonic

import chess
import chess.syzygy
import numpy as np

from benchmarks.data.v64_rl import (BATCH, CAP, DEV, OTHER, PARENT, WORK, cpu, dev_lines,
                                     guard, output, pinned, stamp, weight)
from benchmarks.evaluation import conversion
from benchmarks.evaluation.puzzle_cache import PuzzleCache
from benchmarks.evaluation.rev2_dev_checks import PUBLIC, SOURCES, STARTS, TABLES
from benchmarks.evaluation.rev2_matches import BLOCK, L1, blocks, digest, load, read, save
from benchmarks.training.v64_rl import ARMS, ROUNDS
from benchmarks.training.v64_rl_run import contract, load_manifest, model_path

PANELS = ("parent", *ARMS)
HELD = ("book6222", "l1")
PUZZLES = "v25/public-cache/b44d4dde986e0e9b5464439a93a945320582af602cc936daaa461b221737b02a.npz"
PIN = "f18edcdc4474ffb6b46b0ba7c58d75e92696ce2cfa2f172fad106d4c8dc746eb"


def player_path(work, name):
    if name == "parent":
        return weight(work, PARENT)
    if name == HELD[0]:
        return weight(work, OTHER)
    if name == HELD[1]:
        return pinned(work / "v23/kilroy/weights.safetensors", L1)
    if name not in ARMS:
        raise ValueError("Unexpected candidate")
    path = model_path(work, name, ROUNDS)
    record = load_manifest(path)
    expected = read(path.parents[1] / "complete.json")
    if (record["arm"] != name or record["round"] != ROUNDS or stamp(record) != expected[name]
            or record["contract"] != stamp(contract(work))):
        raise ValueError("Unverified final player")
    return path


def opponents(name):
    return HELD if name == "parent" else ("parent", *HELD)


def guarded_player(work, player):
    def choose(boards):
        moves = []
        for i in range(0, len(boards), BATCH):
            guard(work)
            moves.extend(player(boards[i:i+BATCH]))
        return moves
    return choose


def match(work, directory, lines, candidate, opponent):
    import mlx.core as mx
    play, meta = load(candidate)
    rival, info = load(opponent)
    manifest = dict(candidate=meta, opponent=info, books=DEV, opening_order=stamp(lines), cap=CAP,
                    device="cpu", mlx=mx.__version__, python_chess=chess.__version__,
                    block_size=BLOCK, inference_batch=BATCH,
                    rules="Greedy first maximum, queen promotions, immediate draw claims, no search")
    directory.mkdir(exist_ok=True, parents=True)
    save(directory / "manifest.json", manifest)
    players = tuple(guarded_player(work, f) for f in (play, rival))
    _, result = blocks(directory, lines, manifest, players)
    return result


def tactics(work, net):
    from gep.evaluation.puzzles import read_puzzles
    names = read_puzzles(pinned(work / PUBLIC, SOURCES[PUBLIC]))
    with np.load(pinned(work / PUZZLES, PIN), allow_pickle=False) as f:
        panel = PuzzleCache(**dict(f))
    np.testing.assert_array_equal(panel.names, [row["PuzzleId"] for row in names])

    def player(*inputs):
        guard(work)
        return net(*inputs)

    stats = panel.score(player, batch=BATCH, return_solved=True)
    flags = stats.pop("solved_flags")
    return dict(summary=stats, puzzles=flags, sha256=PIN)


def endings(work, net):
    from benchmarks.selfplay.half_arena import choices
    starts = read(pinned(work / STARTS, SOURCES[STARTS]))
    tables = work / "v46/tables"
    for filename, sha in read(pinned(work / TABLES, SOURCES[TABLES])).items():
        guard(work)
        pinned(tables / filename, sha)
    records = []
    with chess.syzygy.open_tablebase(str(tables)) as tb:
        player = guarded_player(work, lambda group: choices(net, group))
        result = conversion.evaluate(player, starts, tb, seed=6002, cap=1000, records=records)
    if result["incomplete"] or [r["fen"] for r in records] != starts:
        raise ValueError("Incomplete endgames")
    return dict(summary=result, histories=records, sha256=SOURCES[STARTS])


def run(work, players):
    cpu(work)
    from benchmarks.training.rev2 import load_model
    lines = dev_lines(work)
    if len(lines) != 320 or len({tuple(x) for x in lines}) != 320:
        raise ValueError("Expected 320 unique development lines")
    for name in players:
        guard(work)
        path = player_path(work, name)
        net = load_model(path)
        folder = output(work) / "eval" / name
        folder.mkdir(exist_ok=True, parents=True)
        for tag, grader in (("puzzles", tactics), ("endings", endings)):
            guard(work)
            target = folder / (tag+".json")
            if not target.exists():
                t = monotonic()
                result = grader(work, net)
                save(target, dict(weights=digest(path), record=result, stamp=stamp(result),
                                  seconds=monotonic()-t))
            result = read(target)
            if result["weights"] != digest(path) or stamp(result["record"]) != result["stamp"]:
                raise ValueError("Wrong player or panel record")
            print(name, tag, result["record"]["summary"], round(result["seconds"], 2), "s", flush=True)
        for rival in opponents(name):
            guard(work)
            t = monotonic()
            print("Evaluating", name, "vs", rival, flush=True)
            result = match(work, folder / rival, lines, path, player_path(work, rival))
            print(name, rival, result["observed_score_bounds"], round(monotonic()-t, 2), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--players", choices=PANELS, nargs="+", default=PANELS)
    run(**vars(parser.parse_args()))
