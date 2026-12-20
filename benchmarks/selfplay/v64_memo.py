"""Time exact decision reuse in greedy development games with a recurrent fixed rival."""

import argparse
from functools import partial
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import chess

from benchmarks.data.v64_rl import DEV, MODELS, PARENT, cpu, load, pinned
from benchmarks.evaluation.rev2_matches import L1, digest, l1_long, read, replay, save
from benchmarks.evaluation.v64_endpoints import guard
from benchmarks.reporting import rev2_endpoint_games as league, v64_endpoints as study
from benchmarks.reporting.v64_reuse import position
from benchmarks.selfplay import trajectory_arena, v64_fast


class Decisions:
    """One model per instance. Keep only its chosen move. Deduplicate within a batch."""

    def __init__(self, policy):
        self.policy = policy
        self.cache = {}
        self.total = 0
        self.reused = 0

    def record(self, key, move):
        if self.cache.setdefault(key, move) != move:
            raise ValueError("Conflicting decisions for an identical position")

    def __call__(self, boards):
        if not boards or any(type(b) is not chess.Board or b.chess960 for b in boards):
            raise ValueError("Expected nonempty standard games")
        keys = [position(b) for b in boards]
        missing = {k: b for k, b in zip(keys, boards, strict=True) if k not in self.cache}
        if missing:
            outputs = self.policy(list(missing.values()))
            for k, move in zip(missing, outputs, strict=True):
                self.record(k, move)
        self.total += len(boards)
        self.reused += len(boards)-len(missing)
        return [self.cache[k] for k in keys]


def prepare(work, decision):
    sources = study.baseline()["sources"]
    ref = read(pinned(league.RESULTS/"v63-endpoint-games.json", sources["games"]))
    contract = read(pinned(league.RESULTS/"v63-size-plan.json", ref["sources"]["size-plan"]))["contract"]
    root = work/"v63/size/endpoint-games"
    target, loaded, games, inputs = None, 0, 0, []
    start = perf_counter()
    for name in ("blunder", "book"):
        for mark, group in ref["scores"][name+"-vs-l1"].items():
            for item in group["by_seed"]:
                guard(work)
                folder = league.location(work, root, name, int(mark), item["seed"], "l1", contract)
                summary = read(pinned(folder/"summary.json", item["receipt"]))
                if (summary["opponent"]["weights_sha256"] != L1
                        or summary["candidate"]["weights_sha256"] != item["weights"]
                        or summary["openings_sha256"] != DEV["v63/openings/final.json"]):
                    raise ValueError("Different opponent, player or book")
                if item["weights"] == MODELS[PARENT]:
                    if target is not None or item["seed"] != 6221:
                        raise ValueError("Different target")
                    target = folder, summary
                    continue
                inputs.append(item["receipt"])
                for filename, sha in sorted(summary["blocks_sha256"].items()):
                    for row in read(pinned(folder/filename, sha))["games"]:
                        games += 1
                        b = chess.Board()
                        for i, uci in enumerate(row["line"]):
                            key = position(b) if i >= row["opening_plies"] and b.turn != row["candidate_white"] else None
                            move = b.push_uci(uci)
                            if key is not None:
                                decision.record(key, move)
                                loaded += 1
    elapsed = perf_counter()-start
    if target is None or len(set(inputs)) != 18 or games != 18*192:
        raise ValueError("Incomplete source games")
    return target, dict(source=sources["games"], seconds=elapsed, inputs=inputs,
                        games=games, loaded=loaded, unique=len(decision.cache))


def summarize(trials, setup_s):
    if len(trials) != 6 or not 0 <= setup_s < math.inf:
        raise ValueError("Expected six paired rounds and valid preparation")
    for t in trials:
        if (not all(0 < t[k] < math.inf for k in ("plain", "lookup"))
                or t["plies"] != sum(d["total"] for d in t["players"])
                or not all(0 <= d["reused"] <= d["total"] for d in t["players"])):
            raise ValueError("Incorrect move counts or times")
    plain, lookup = (sum(t[k] for t in trials) for k in ("plain", "lookup"))
    ratios = [t["plain"]/t["lookup"] for t in trials]
    faster = sum(r > 1 for r in ratios)
    total = sum(t["plies"] for t in trials)
    reused = [sum(t["players"][j]["reused"] for t in trials) for j in range(2)]
    return dict(plain_s=plain, lookup_s=lookup, including_setup_s=lookup+setup_s,
                trials_to_recover_setup=math.ceil(setup_s/(plain-lookup)) if plain > lookup else None,
                plies=total, reused=reused, fraction_reused=sum(reused)/total,
                median_gain=median(ratios), ratios=ratios, faster=faster,
                qualifies=median(ratios) >= 1.05 and faster >= 5)


def run(work):
    cpu(work)
    import mlx.core as mx
    nets = (load(work, PARENT), l1_long(pinned(work/"v23/kilroy/weights.safetensors", L1)))
    plain = [partial(v64_fast.choices, m) for m in nets]
    lookup = [Decisions(p) for p in plain]
    (folder, meta), setup = prepare(work, lookup[1])
    print("Loaded", setup["loaded"], "in", setup["seconds"], "seconds", flush=True)
    path = "v63/openings/final.json"
    openings = read(pinned(work/path, DEV[path]))
    for policy in plain:
        policy(trajectory_arena._starts(openings[:16]))
    trials = []
    for i in range(6):
        start = 16*i
        lines = openings[start:start+16]
        name = f"block-{start//32*32:06}.json"
        offset = 2*(start%32)
        target = read(pinned(folder/name, meta["blocks_sha256"][name]))["games"][offset:offset+32]
        replay(target, lines, 320, start)
        row = dict(plies=sum(len(g["line"])-g["opening_plies"] for g in target))
        for label, players in ([("plain", plain), ("lookup", lookup)][::1 if i%2 == 0 else -1]):
            guard(work)
            begin = perf_counter()
            completed = trajectory_arena.play(players, lines, incremental=True)
            row[label] = perf_counter()-begin
            for game in completed:
                game["opening"] += start
            if completed != target:
                raise ValueError("Recorded trajectories differ")
        row["players"] = [dict(total=p.total, reused=p.reused) for p in lookup]
        for p in lookup:
            p.total = p.reused = 0
        trials.append(row)
        print(i, row, flush=True)
    return dict(manifest=digest(folder/"manifest.json"), mlx=mx.__version__, chess=chess.__version__,
                script=digest(Path(__file__)), seed=6221, games=192, setup=setup, trials=trials,
                **summarize(trials, setup["seconds"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    work = p.parse_args().work.resolve()
    out = work/"v64/speed/memo.json"
    if out.exists():
        raise FileExistsError(out)
    result = run(work)
    save(out, result)
    print(out, result["median_gain"], result["qualifies"])


if __name__ == "__main__":
    main()
