"""Collect matched successful finishes, keeping all test roots separate."""
import argparse
from collections import Counter
from pathlib import Path
import random

import chess
import chess.syzygy
import numpy as np

from benchmarks.data import finish_positions as fp, v64_queen as source
from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import conversion, v64_queen as queen
from benchmarks.evaluation.rev2_matches import digest, load, read, save
from benchmarks.evaluation.v64_queen_solve import load_table

SEED = 640711
ARMS = ("retainQ", "retainB")
MANIFEST = "fdf588df19c5d63fd4547b2a9102f511312e71fb21cedbfb1d287be72a614fe7"
ROUNDS = ("c06b730b0f397ae70d2f16da15505926a31b3a7e9896060eb950fb1e92e4a0cc",
          "e4b598a6a717ebdfdf231ce8397151b0657e049530fe93821ff4fa8cff999a22")
N = 512


def guard(work):
    source.guard(work)
    if (work / "v64/retention/STOP").exists():
        raise SystemExit("Stop requested")


def original(work):
    root = work / "v64/queen"
    meta = read(check(root / "data/manifest.json", MANIFEST))
    trained = set()
    for i, stamp in enumerate(ROUNDS, 1):
        folder = root / f"round{i}"
        spec = read(check(folder / "plan.json", stamp))
        if spec["stage"] != i or spec["count"] != N or spec["data"] != MANIFEST:
            raise ValueError("Different queen lessons")
        for seed in source.PARENTS:
            rows = read(check(folder / f"{seed}.json", spec["rows"][str(seed)]))
            trained.update(r["group"] for r in rows)
    graph = source.load_data(work)
    if not trained.issubset(set(graph["pool"])):
        raise ValueError("Old lesson in a protected family")
    prior = read(check(root / "data/pawns.json", meta["files"]["pawns.json"]))
    return graph, trained, prior


def pawn_starts(rng, tb, deny, requirements, stop):
    remaining = Counter(requirements)
    out = []
    for attempt in range(1_000_000):
        if not attempt % 256:
            stop()
        extra = rng.choice(sorted({e for e, _ in remaining}))
        b = fp.draw_board(rng, before=True, extra=extra)
        if not b.is_valid() or b.is_game_over() or b.legal_moves.count() < 2:
            continue
        value = conversion._wdl(b, tb)
        group = (extra, value)
        if group not in remaining:
            continue
        key = fp.key(b)
        if key in deny:
            continue
        deny.add(key)
        out.append(dict(fen=b.fen(), bishop=extra, wdl=value))
        remaining[group] -= 1
        if not remaining[group]:
            del remaining[group]
        if not remaining:
            rng.shuffle(out)
            return out
    raise RuntimeError(f"Insufficient unique starts {remaining}")


def tests(graph, families, count=2048):
    rng = np.random.default_rng(SEED)
    selected = rng.choice(sorted(families), count, replace=False)
    choices = {int(g): [] for g in selected}
    for i in np.flatnonzero(graph["optimal_a"] < source.INF):
        g = int(graph["groups"][i])
        if g in choices:
            choices[g].append(int(i))
    return [dict(raw=int(rng.choice(ids)), black=bool(rng.integers(2))) for ids in choices.values()]


def starts(work, graph, trained, prior, tb):
    """Draw test roots before demonstration games and return the admissible lessons."""
    root = work / "v64/retention"
    deny, sizes = source.excluded(work)
    deny.update(fp.key(chess.Board(row["fen"])) for row in prior)
    eligible = set(graph["pool"]) - trained
    exact = tests(graph, eligible)
    groups = {int(graph["groups"][row["raw"]]) for row in exact}
    if len(groups) != 2048 or not groups.issubset(eligible):
        raise ValueError("Queen split is contaminated")
    rng = random.Random(SEED)
    stop = lambda: guard(work)
    evaluation = pawn_starts(rng, tb, deny, {(b, v): n for b in (True, False)
                                             for v, n in [(2, 1024), (0, 256)]}, stop)
    supply = pawn_starts(rng, tb, deny, {(True, 2): 1024, (False, 2): 1024}, stop)
    save(root / "starts.json", dict(seed=SEED, **sizes, exact=exact, evaluation=evaluation, supply=supply))
    return supply, eligible - groups, deny


def games(work, folder, path, starts, tb, defense):
    """Play in resumable blocks and record the inputs and each output digest."""
    import mlx.core as mx
    guard(work)
    folder.mkdir(parents=True, exist_ok=True)
    choose, info = load(path)
    if mx.default_device() != mx.cpu:
        raise RuntimeError("Expected CPU play")
    save(folder / "spec.json", dict(player=info, genesis=digest(work / "v64/retention/starts.json"),
                                    cap=queen.CAP, block=queen.BLOCK, opponent=digest(Path(conversion.__file__)),
                                    script=digest(Path(__file__)), defense=defense,
                                    mlx=mx.__version__, chess=chess.__version__))

    def player(boards):
        guard(work)
        return choose(boards)

    all_games, blocks = [], []
    for i in range(0, len(starts), queen.BLOCK):
        guard(work)
        file = folder / f"games-{i}.json"
        if not file.exists():
            output = []
            conversion.evaluate(player, [r["fen"] for r in starts[i:i+queen.BLOCK]], tb,
                                seed=defense, cap=queen.CAP, records=output)
            save(file, output)
        all_games.extend(read(file))
        blocks.append(digest(file))
    receipt = dict(plan=digest(folder / "spec.json"), blocks=blocks)
    save(folder / "manifest.json", receipt)
    return all_games


def candidates(game, bishop):
    """Only moves from won games, after promotion with the specified material."""
    b = chess.Board(game["fen"])
    side = b.turn
    if (not b.is_valid() or bool(b.bishops) != bishop or not b.pawns or b.queens
            or game["wdl"] != 2):
        raise ValueError("Expected a winning pawn start with the intended material")
    if game["result"] != ("1-0" if side else "0-1"):
        return []
    options = []
    for ply, move in enumerate(game["line"]):
        if (b.turn == side and b.queens and bool(b.bishops) == bishop and
                b.occupied.bit_count() == 3 + int(bishop) and b.legal_moves.count() > 1):
            options.append(dict(ply=ply, fen=b.fen(), target=[move]))
        b.push_uci(move)
    result = b.outcome(claim_draw=True)
    if not result or result.winner != side or result.result() != game["result"]:
        raise ValueError("Unverified win")
    return options


def lessons(graph, allowed, deny, games, starts, seed, count=N):
    rng = random.Random(SEED + seed)
    chosen = {a: [] for a in ARMS}
    used = set()
    for i, (game, row) in enumerate(zip(games, starts, strict=True)):
        if row["fen"] != game["fen"]:
            raise ValueError("Wrong demonstration game")
        arm = ARMS[int(row["bishop"])]
        if len(chosen[arm]) == count:
            continue
        options = candidates(game, row["bishop"])
        rng.shuffle(options)
        for option in options:
            b = chess.Board(option["fen"])
            key = fp.key(b)
            if key in deny or key in used:
                continue
            if not row["bishop"] and int(graph["groups"][queen.raw_state(b, b.turn)]) not in allowed:
                continue
            chosen[arm].append(dict(**option, game=i))
            used.add(key)
            break
    if len(used) != 2*count:
        raise ValueError(f"Insufficient winning demonstrations {[(k, len(v)) for k, v in chosen.items()]}")
    return chosen


def collect(work):
    source.cpu()
    guard(work)
    root = work / "v64/retention"
    root.mkdir(parents=True, exist_ok=True)
    graph, trained, prior = original(work)
    with chess.syzygy.open_tablebase(str(work / "v46/tables")) as tb:
        supply, allowed, deny = starts(work, graph, trained, prior, tb)
        print(len(allowed), "unused queen families after setting aside tests", flush=True)
        for seed in source.PARENTS:
            folder = root / f"demonstrations/{seed}"
            records = games(work, folder, source.parent(work, seed), supply, tb, SEED+1)
            table = load_table(work / f"v64/queen/solves/{seed}-parent")
            audit = queen.verify(records, supply, graph["groups"], trained, table, lambda: guard(work))
            selected = lessons(graph, allowed, deny, records, supply, seed)
            save(folder / "selected.json", dict(parent=seed, manifest=digest(folder / "manifest.json"),
                                               rows=selected, wins=sum(audit["outcomes"])))
            print(seed, sum(audit["outcomes"]), "wins,", N, "lessons per material type", flush=True)
    guard(work)
    save(root / "collection.json", dict(code=digest(Path(__file__)), data=MANIFEST, rounds=list(ROUNDS),
                                        starts=digest(root / "starts.json"), selections={
                                            str(s): digest(root / f"demonstrations/{s}/selected.json")
                                            for s in source.PARENTS}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if args.execute:
        collect(args.work.resolve())
    else:
        print("Add --execute to play 4,096 demonstration games on CPU.")
