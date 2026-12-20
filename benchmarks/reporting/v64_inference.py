"""Interleave full greedy CPU decisions for four matched 10M fits."""
import argparse
from hashlib import sha256
from pathlib import Path
import platform
from time import perf_counter_ns

import chess
import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import v64_endpoints as dev
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import rev2_cost_checks as costs, v64_attention as wide, v64_depth as deep
from benchmarks.selfplay.half_arena import choices
from benchmarks.training import rev2, v64_attention, v64_blunder as smaller, v64_depth

NAMES = ("book", "blunder", "twelve", "three")
BATCHES = (1, 32, 96)
REPEATS = 8


def players(work):
    control, spec, study = v64_depth.inputs(work)
    folder = work / f"v64/depth/{control.seed}"
    if read(folder/"study.json") != study:
        raise ValueError("Different depth trial")
    three = deep.player(folder/"full", v64_depth.schedule(spec, "full"), control.row["curve"])
    root = work / "v64/attention"
    design, _, shards, _, _ = v64_attention.protocol(work)
    if read(root/"study.json") != design:
        raise ValueError("Different attention trial")
    twelve, net = wide.checked(root, "long", shards)
    book, blunder = smaller.cohort(work, 10)[10]
    fits = dict(book=book, blunder=blunder, twelve=twelve, three=three)
    if (book.identity() != control.identity() or len({f.row["weights_sha256"] for f in fits.values()}) != 4
            or any(f.seed != 6411 or f.millions != 10 or f.row["shards"] != shards for f in fits.values())):
        raise ValueError("Different weights, data or seeds")
    models = {k: net if k == "twelve" else rev2.load_model(f.weights) for k, f in fits.items()}
    return fits, models


def order(index):
    """One balanced group of four orders covers each directed neighbor pair."""
    return [(i+index) % 4 for i in (0, 1, 3, 2)]


def measure(boards, batch, decide, stop, *, clock=perf_counter_ns):
    if len(decide) != 4 or batch not in BATCHES or not boards or len(boards) % batch:
        raise ValueError("Expected complete four-player decision batches")
    calls = len(boards)//batch
    ns = np.zeros((len(decide), REPEATS, calls), np.int64)
    moves = [[None]*len(boards) for _ in decide]
    for play in decide:
        for i in range(0, max(batch, min(32, len(boards))), batch):
            stop()
            play(boards[i:i+batch])
    for j in range(REPEATS):
        for i in range(calls):
            stop()
            group = boards[i*batch:(i+1)*batch]
            for k in order(j+i):
                begin = clock()
                played = decide[k](group)
                ns[k, j, i] = clock()-begin
                for l, (b, move) in enumerate(zip(group, played, strict=True), i*batch):
                    if move not in b.legal_moves or moves[k][l] not in (None, move.uci()):
                        raise ValueError("Illegal or inconsistent greedy move")
                    moves[k][l] = move.uci()
    return dict(ns=ns.tolist(), moves=moves)


def summarize(raw, boards):
    reports = {}
    n = len(boards)
    if set(raw) != {str(b) for b in BATCHES} or not n or any(n % b for b in BATCHES):
        raise ValueError("Missing timings")
    for batch in BATCHES:
        key = str(batch)
        ns = np.asarray(raw[key]["ns"])
        moves = raw[key]["moves"]
        if (ns.shape != (4, REPEATS, n//batch) or ns.dtype.kind != "i" or (ns <= 0).any()
                or len(moves) != 4 or any(len(m) != n for m in moves)):
            raise ValueError("Invalid clock samples or decisions")
        totals = ns.sum(2)
        rows = {}
        for i, name in enumerate(NAMES):
            if any(chess.Move.from_uci(m) not in b.legal_moves for m, b in zip(moves[i], boards, strict=True)):
                raise ValueError("Illegal saved decision")
            ratios = totals[i]/totals[0]
            rows[name] = dict(median_ms=float(np.median(ns[i])/1e6), p95_ms=float(np.quantile(ns[i], .95)/1e6),
                              decisions_s=float(REPEATS*n*1e9/totals[i].sum()), ratio=float(np.median(ratios)),
                              round_ratios=ratios.tolist(), changed_vs_single=sum(
                                  a != b for a, b in zip(moves[i], raw["1"]["moves"][i], strict=True)))
        reports[key] = rows
    return reports


def run(work, *, execute=False):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    root = work / "v64/inference"
    root.mkdir(exist_ok=True)
    stop = lambda: dev.guard(work)
    stop()
    fits, models = players(work)
    boards = costs.latency_boards(work)
    design = dict(models={k: dict(**f.identity(), params=f.row["params"], passes=f.row["passes"])
                          for k, f in fits.items()}, device="cpu", system=platform.platform(), mlx=mx.__version__,
                  script=digest(Path(__file__)), decisions=digest(Path(costs.__file__)), positions=len(boards),
                  panel=sha256("\n".join(b.fen() for b in boards).encode()).hexdigest(), rounds=REPEATS)
    save(root/"plan.json", design)
    decide = [lambda batch, model=models[k]: list(choices(model, batch)) for k in NAMES]
    data = root/"raw.json"
    if execute and not data.exists():
        samples = {str(b): measure(boards, b, decide, stop) for b in BATCHES}
        save(data, dict(plan=digest(root/"plan.json"), samples=samples))
        save(root/"timed.json", dict(raw=digest(data)))
    record = read(check(data, read(root/"timed.json")["raw"]))
    if record["plan"] != digest(root/"plan.json"):
        raise ValueError("Changed timing plan")
    raw = record["samples"]
    results = summarize(raw, boards)
    if not execute:
        for b in BATCHES:
            for i, play in enumerate(decide):
                found = []
                for j in range(0, len(boards), b):
                    stop()
                    found.extend(m.uci() for m in play(boards[j:j+b]))
                if found != raw[str(b)]["moves"][i]:
                    raise ValueError("Different replayed decisions")
    out = dict(**design, raw=digest(data), batches=results)
    save(root/"summary.json", out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--execute", action="store_true", help="Collect missing timings. Otherwise verify every choice.")
    args = p.parse_args()
    summary = run(args.work.resolve(), execute=args.execute)
    for b, rows in summary["batches"].items():
        print(b, {k: (round(v["median_ms"], 3), round(v["ratio"], 3)) for k, v in rows.items()})
