"""Greedy games with separately loaded depths, CPU endgames and conservative selection."""
import argparse
from pathlib import Path

import chess
import chess.syzygy
import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import conversion, rev2_matches as arena, v66, v66_sweep
from benchmarks.evaluation.rev2_league import RIVALS, opening_book
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.selfplay.half_arena import choices

BATCH = 12
CAP = 320


def cpu():
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550 << 20)


def book(work, selection):
    name = "final" if selection else "extra"
    path, sha, families = opening_book(work, name)
    if (len(families), len(set(families))) != ((96, 50) if selection else (320, 320)):
        raise ValueError("Different evaluation panel")
    return arena.book(check(path, sha)), families


def load(work, who, stop):
    if isinstance(who, str):
        file, sha = RIVALS[who]
        move, meta = arena.load(check(work/file, sha))
    else:
        path, depth = who
        net = v66.at_depth(path, depth)
        meta = dict(**v66.identity(path), eval_passes=depth, inference="rev2")

        def move(boards):
            return choices(net, boards)

    def choose(boards):
        answer = []
        for i in range(0, len(boards), BATCH):
            stop()
            answer.extend(move(boards[i:i+BATCH]))
        return answer
    return choose, meta


def points(games):
    values = []
    for g in games:
        white = float(g["candidate_white"])
        value = {"1-0": white, "0-1": 1-white, "1/2-1/2": .5, "*": None}[g["result"]]
        values.append((0, 1) if value is None else (value, value))
    return np.asarray(values).reshape(-1, 2, 2).mean(1)


def match(work, folder, study, first, second, stop, *, verify=False):
    """Match identity includes pass count, full opening order and actual checkpoint hash."""
    from benchmarks.evaluation.rev2_dev_checks import stamp
    stop()
    lines, families = study
    a, pa = load(work, first, stop)
    b, pb = load(work, second, stop)
    spec = dict(candidate=pa, opponent=pb, opening_order=stamp(lines), cap=CAP,
                device="cpu", mlx=mx.__version__, chess=chess.__version__, batch=BATCH,
                code=digest(Path(__file__)), referee=digest(Path(arena.__file__)))
    folder.mkdir(exist_ok=True, parents=True)
    save(folder/"manifest.json", spec)
    games, row = arena.blocks(folder, lines, spec, None if verify else (a, b))
    bounds = points(games)
    stats = {k: row[k] for k in ("games", "wins", "draws", "losses", "incomplete",
                                  "observed_score_bounds", "manifest_sha256")}
    stats.update(arena.grouped_interval(bounds, families), receipt=digest(folder/"summary.json"))
    np.testing.assert_allclose(stats["observed_score_bounds"], bounds.mean(0))
    print(folder.name, stats["observed_score_bounds"], stats["paired_bootstrap_95pct"], flush=True)
    return stats, bounds


def endings(work, folder, who, stop):
    """Keep the final game histories on the SSD and report paired outcome flags."""
    stop()
    player, meta = load(work, who, stop)
    cases = v66.cases
    roots = read(check(work/cases.STARTS, cases.SOURCES[cases.STARTS]))
    tables = work/"v46/tables"
    for name, sha in read(check(work/cases.TABLES, cases.SOURCES[cases.TABLES])).items():
        check(tables/name, sha)
    spec = dict(**meta, starts=cases.SOURCES[cases.STARTS], tables=cases.SOURCES[cases.TABLES],
                seed=6002, cap=1000, batch=BATCH, mlx=mx.__version__, chess=chess.__version__,
                code=digest(Path(__file__)))
    folder.mkdir(exist_ok=True, parents=True)
    save(folder/"plan.json", spec)
    path, seal = folder/"games.json", folder/"receipt.json"
    if not seal.exists():
        records = []
        with chess.syzygy.open_tablebase(str(tables)) as table:
            summary = conversion.evaluate(player, roots, table, seed=6002, cap=1000, records=records)
        save(path, dict(summary=summary, records=records))
        save(seal, dict(plan=digest(folder/"plan.json"), games=digest(path)))
    receipt = read(seal)
    if receipt["plan"] != digest(folder/"plan.json"):
        raise ValueError("Ending protocol changed")
    cached = read(check(path, receipt["games"]))
    raw = cached["summary"]
    records = cached["records"]
    if raw["incomplete"] or [r["fen"] for r in records] != roots:
        raise ValueError("Invalid ending completion")
    flags = {"wins": [], "draws": []}
    for r in records:
        winner = "1-0" if chess.Board(r["fen"]).turn else "0-1"
        win = r["result"] == winner
        if r["wdl"] == 2:
            flags["wins"].append(win)
        else:
            flags["draws"].append(win or r["result"] == "1/2-1/2")
    if ([len(x) for x in flags.values()] != [256, 256]
            or [sum(x) for x in flags.values()] != [raw["wins_converted"], raw["draws_saved"]]):
        raise ValueError("Inconsistent ending results")
    result = dict(wins=raw["wins_converted"], draws=raw["draws_saved"], receipt=digest(seal))
    print(folder.name, result, flush=True)
    return result, flags


def choose_depths(scores, longer):
    def floor(d):
        return scores[str(d)]["observed_score_bounds"][0]
    if longer <= 4 or set(scores) != {"3", "4", str(longer)}:
        raise ValueError("Need all three candidate depths")
    high = 4 if floor(4) >= floor(longer) else longer
    return dict(high=high, primary=3 if floor(3) >= floor(high) else high)


def screen(work, name):
    stop = lambda: v66.guard(work)
    stop()
    player = v66.player(work, name)
    source = work/"v66/sweep"/name
    plan = read(source/"plan.json")
    sweep = read(source/"summary.json")
    high = v66_sweep.longer(sweep["rows"])
    if (sweep["plan"] != digest(source/"plan.json") or plan["weights"] != digest(player)
            or sweep["data"] != digest(source/"cases.npz") or high != sweep["longer"]
            or plan["depths"] != list(v66.DEPTHS) or plan["code"] != digest(Path(v66_sweep.__file__))):
        raise ValueError("Invalid sweep inputs")
    root = work/"v66/screen"/name
    suite = book(work, True)
    scores, outcomes = {}, {}
    for d in (3, 4, high):
        scores[str(d)], _ = match(work, root/f"{d}-vs-2", suite, (player, d), (player, 2), stop)
    selected = choose_depths(scores, high)
    for d in (2, 3, 4, high):
        outcomes[str(d)], _ = endings(work, root/f"endings-{d}", (player, d), stop)
    save(root/"summary.json", dict(**selected, player=v66.identity(player),
                                   sweep=digest(source/"summary.json"), scores=scores, endings=outcomes))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=v66.WORK)
    p.add_argument("--players", nargs="+", choices=tuple(v66.PLAYERS), default=list(v66.PLAYERS))
    args = p.parse_args()
    cpu()
    for key in args.players:
        print("Frozen matches", key, flush=True)
        screen(args.work.resolve(), key)
