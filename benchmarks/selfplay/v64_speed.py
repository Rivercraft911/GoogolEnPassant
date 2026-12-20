"""Measure generation and rule checks on already played Book vs L1-long CPU games."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import chess
import numpy as np

from benchmarks.data.v64_rl import DEV, PARENT, cpu, load, pinned
from benchmarks.evaluation.rev2_matches import L1, digest, l1_long, read, save
from benchmarks.selfplay import half_arena, trajectory_arena, v64_fast


def compare(work, stop):
    cpu(work)
    import mlx.core as mx
    from benchmarks.data.v64_rl import MODELS
    from benchmarks.evaluation.rev2_matches import replay

    book = load(work, PARENT)
    rival = l1_long(pinned(work/"v23/kilroy/weights.safetensors", L1))
    folder = work/"v63/size/endpoint-games/book-10m-vs-l1/6221"
    manifest = read(folder/"manifest.json")
    path = "v63/openings/final.json"
    openings = read(pinned(work/path, DEV[path]))
    if (len(openings) != 96 or manifest["candidate"]["weights_sha256"] != MODELS[PARENT]
            or manifest["opponent"]["weights_sha256"] != L1 or manifest["block_size"] != 32
            or manifest["openings_sha256"] != DEV[path] or manifest["cap"] != 320):
        raise ValueError("Wrong opponents, rules or openings")
    manifest_sha = digest(folder/"manifest.json")

    def run(lines, fast):
        policy_s = 0.
        def player(model):
            def choose(boards):
                nonlocal policy_s
                stop()
                begin = perf_counter()
                moves = (v64_fast.choices(model, boards) if fast
                         else list(half_arena.choices(model, boards)))
                policy_s += perf_counter() - begin
                return moves
            return choose
        start = perf_counter()
        games = trajectory_arena.play([player(book), player(rival)], lines, incremental=fast)
        elapsed = perf_counter() - start
        n = sum(len(g["line"]) - g["opening_plies"] for g in games)
        return games, dict(plies=n, seconds=elapsed, policy_s=policy_s, other_s=elapsed-policy_s,
                           plies_per_second=n/elapsed)

    warm = trajectory_arena._starts(openings[:16])
    for net in (book, rival):
        if v64_fast.choices(net, warm) != list(half_arena.choices(net, warm)):
            raise ValueError("Warmup moves disagree")
    trials = []
    for i in range(6):
        start = 16*i
        lines = openings[start:start+16]
        prior = read(folder / f"block-{start//32*32:06}.json")
        if prior["manifest_sha256"] != manifest_sha:
            raise ValueError("Invalid block")
        offset = (start % 32) * 2
        expected = prior["games"][offset:offset+32]
        replay(expected, lines, 320, start)
        trial = {}
        for fast in (bool(i % 2), not bool(i % 2)):
            name = "fast" if fast else "reference"
            games, trial[name] = run(lines, fast)
            for game in games:
                game["opening"] += start
            if games != expected:
                raise ValueError("Moves, seat, opening or outcome differ from original games")
            print(start, name, trial[name], flush=True)
        trial["speedup"] = trial["reference"]["seconds"]/trial["fast"]["seconds"]
        trials.append(trial)
    return dict(trials=trials, games=192, plies=sum(t["reference"]["plies"] for t in trials),
                seed=6221, batch=16, manifest=manifest_sha, candidate=MODELS[PARENT],
                reference=L1, python_chess=chess.__version__, mlx=mx.__version__, numpy=np.__version__,
                improvement=median(t["speedup"] for t in trials))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    def stop():
        if any((d/"STOP").exists() for d in (work/"v63/control", work/"v64", out.parent)):
            raise SystemExit("Stop requested")
    stop()
    result = compare(work, stop)
    save(out, result)
    print("Matched", result["games"], result["plies"], result["improvement"])


if __name__ == "__main__":
    main()
