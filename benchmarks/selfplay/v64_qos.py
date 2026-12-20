"""Measure CPU decision rates under two local scheduling classes on the same boards."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

import chess
import numpy as np

from benchmarks.data.v64_rl import MODELS, PARENT, cpu, load, pinned
from benchmarks.evaluation.rev2_matches import L1, digest, l1_long, read, save
from benchmarks.evaluation.v64_endpoints import guard
from benchmarks.reporting import v64_endpoints
from benchmarks.selfplay.half_arena import choices


ROUNDS, ROWS, WARM, BATCH, SEED = 3, 256, 32, 32, 641135
PLAYERS = ("book", "l1")


def sample(work):
    src = v64_endpoints.baseline()["sources"]["games"]
    games = read(pinned(v64_endpoints.RESULTS/"v63-endpoint-games.json", src))
    rows = games["scores"]["book-vs-l1"]["10"]["by_seed"]
    record, = [r for r in rows if r["seed"] == 6221]
    folder = work/"v63/size/endpoint-games/book-10m-vs-l1/6221"
    meta = read(pinned(folder/"summary.json", record["receipt"]))
    if (meta["candidate"]["weights_sha256"] != MODELS[PARENT] or meta["opponent"]["weights_sha256"] != L1
            or meta["openings_sha256"] != games["openings"] or meta["games"] != 192):
        raise ValueError("Wrong match")
    cases = {name: [] for name in PLAYERS}
    for filename, sha in sorted(meta["blocks_sha256"].items()):
        for game in read(pinned(folder/filename, sha))["games"]:
            b = chess.Board()
            for i, move in enumerate(game["line"]):
                if i >= game["opening_plies"]:
                    name = PLAYERS[int(b.turn != game["candidate_white"])]
                    cases[name].append((b.fen(), move))
                b.push_uci(move)
    rng = np.random.default_rng(SEED)
    selected = {}
    for name, boards in cases.items():
        rng.shuffle(boards)
        unique = {}
        for fen, move in boards:
            unique.setdefault(tuple(fen.split()[:4]), (fen, move))
        selected[name] = list(unique.values())[:WARM+ROWS*ROUNDS]
        if len(selected[name]) != WARM+ROWS*ROUNDS:
            raise ValueError("Not enough positions")
    return selected, record["receipt"]


def worker(work, request):
    cpu(work)
    import mlx.core as mx
    nets = dict(book=load(work, PARENT), l1=l1_long(pinned(work/"v23/kilroy/weights.safetensors", L1)))
    results = {}
    for key, net in nets.items():
        warm, *data = request[key]
        if len(warm) != WARM or len(data) != ROWS or mx.default_device() != mx.cpu:
            raise ValueError("Wrong device or input length")
        boards = [chess.Board(fen) for fen, _ in data]
        list(choices(net, [chess.Board(fen) for fen, _ in warm]))
        guard(work)
        start = perf_counter()
        decisions = []
        for i in range(0, ROWS, BATCH):
            decisions.extend(choices(net, boards[i:i+BATCH]))
        seconds = perf_counter()-start
        moves = [m.uci() for m in decisions]
        if len(moves) != ROWS or any(not b.is_legal(m) for b, m in zip(boards, decisions, strict=True)):
            raise ValueError("Invalid decisions")
        results[key] = dict(seconds=seconds, rate=ROWS/seconds, mlx=mx.__version__,
                            changed=sum(m != row[1] for m, row in zip(moves, data, strict=True)),
                            moves=hashlib.sha256(" ".join(moves).encode()).hexdigest())
    return results


def summary(rounds):
    if len(rounds) != ROUNDS or any(set(r) != {"background", "nice"} for r in rounds):
        raise ValueError("Need paired trials")
    results = {}
    for k in PLAYERS:
        a, b = ([r[q][k] for r in rounds] for q in ("background", "nice"))
        if (len({r["mlx"] for r in a+b}) != 1 or any(not 0 < r["rate"] < float("inf") for r in a+b)):
            raise ValueError("Different software or invalid rates")
        rates = [y["rate"]/x["rate"] for x, y in zip(a, b, strict=True)]
        exact = all(x["moves"] == y["moves"] for x, y in zip(a, b, strict=True))
        results[k] = dict(ratios=rates, same_moves=exact, median_gain=median(rates),
                          nice=median(r["rate"] for r in b), background=median(r["rate"] for r in a))
    return dict(players=results, qualified=all(r["same_moves"] and min(r["ratios"]) > 1 for r in results.values()))


def run(work):
    guard(work)
    cases, receipt = sample(work)
    trials = []
    for index in range(ROUNDS):
        offset = WARM+index*ROWS
        data = json.dumps({name: [rows[:WARM], *rows[offset:offset+ROWS]] for name, rows in cases.items()})
        pair = {}
        for bg in (index % 2 == 0, index % 2 == 1):
            guard(work)
            prefix = ["taskpolicy", "-b"] if bg else []
            cmd = prefix+["nice", "-n", "13", sys.executable, "-B", "-m", __spec__.name,
                          "--work", str(work), "--worker"]
            result = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, check=True, text=True)
            key = "background" if bg else "nice"
            pair[key] = json.loads(result.stdout)
            print(index, key, [(k, round(v["rate"]), v["changed"]) for k, v in pair[key].items()], flush=True)
        trials.append(pair)
    return dict(seed=SEED, match=receipt, script=digest(Path(__file__)), batch=BATCH, warmup=WARM,
                decisions=ROWS*ROUNDS*2, rounds=trials, **summary(trials))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    work = args.work.resolve()
    if args.worker:
        print(json.dumps(worker(work, json.load(sys.stdin))))
        return
    data = run(work)
    save(work/"v64/speed/qos.json", data)
    print(data["players"], data["qualified"])


if __name__ == "__main__":
    main()
