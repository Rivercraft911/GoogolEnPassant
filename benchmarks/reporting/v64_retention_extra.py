"""Check exposure to endgame lessons and transfer to the original ordinary games."""
import argparse
from itertools import chain
from pathlib import Path

import chess
import numpy as np

from benchmarks.data import v64_retention as data
from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_matches as arena, v64_queen as queen
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.evaluation.v64_queen_solve import load_table
from benchmarks.reporting import v64_queen as results, v64_retention as primary
from benchmarks.training import v64_queen as training, v64_retention as fit


SOURCE = "d98126735950e27155f7cf3ab0d4b1ea01ae6590b1ebef7640b953e7aad52c53"
PAIRS = (("retainQ", "parent"), ("retainB", "parent"), ("retainQ", "finish"),
         ("retainB", "finish"), ("retainQ", "retainB"))
RULES = "Greedy first maximum, queen promotions, immediate draw claims, no search"


def forbidden(work, seed, graph, selections):
    groups = queen.training_groups(work / "v64/queen", seed, 2)
    for row in selections["retainQ"]:
        b = chess.Board(row["fen"])
        groups.add(int(graph["groups"][queen.raw_state(b, b.turn)]))
    bishops = {data.fp.key(chess.Board(row["fen"])) for row in selections["retainB"]}
    if len(groups) != 3*data.N or len(bishops) != data.N:
        raise ValueError("Repeated training placement")
    return groups, bishops


def reached(game, graph, groups, bishops):
    b = chess.Board(game["fen"])
    side = b.turn
    for move in game["line"]:
        if b.turn == side and b.queens:
            if b.bishops:
                if data.fp.key(b) in bishops:
                    return True
            elif int(graph["groups"][queen.raw_state(b, side)]) in groups:
                return True
        b.push_uci(move)
    return False


def exposures(work, starts, graph, table, games, groups, bishops):
    raw = np.array([r["raw"] for r in starts["exact"]])
    colors = np.array([int(r["black"]) for r in starts["exact"]])
    scores = {"queen": table["a"][colors, raw] < data.source.INF, "pawn_wins": [], "bishop_wins": []}
    hit = dict(queen=np.zeros(len(raw), bool), pawn_wins=[], bishop_wins=[])
    for color, actions in enumerate(table["action"]):
        data.guard(work)
        possible = results.exposure(graph, actions, groups)
        hit["queen"][colors == color] = possible[raw[colors == color]]
    for r, game in zip(starts["evaluation"], games, strict=True):
        if game["fen"] != r["fen"] or game["wdl"] != r["wdl"]:
            raise ValueError("Different conversion game")
        if r["wdl"] != 2:
            continue
        key = "bishop_wins" if r["bishop"] else "pawn_wins"
        hit[key].append(reached(game, graph, groups, bishops))
        win = "1-0" if chess.Board(r["fen"]).turn else "0-1"
        scores[key].append(game["result"] == win)
    return scores, hit


def restrict(rows, panel, totals):
    expected = {(s, a) for s in training.PARENTS for a in primary.ARMS}
    if set(rows) != expected:
        raise ValueError("Missing policies")
    shared = np.ones(totals["starts"], bool)
    scores = {}
    for (seed, arm), (outcomes, exposures_) in rows.items():
        y, hit = (np.asarray(r[panel]) for r in (outcomes, exposures_))
        i = list(training.PARENTS).index(seed)
        if (y.shape != shared.shape or hit.shape != shared.shape or y.dtype != bool or hit.dtype != bool
                or y.sum() != totals["successes"][arm][i]):
            raise ValueError("Different starts or outcomes")
        shared &= ~hit
        scores[seed, arm] = y
    if not shared.any():
        raise ValueError("No shared unexposed starts")
    return primary.grid({k: v[shared] for k, v in scores.items()})


def sensitivity(work, root, report):
    graph, _, _ = data.original(work)
    starts, picks = fit.inputs(work)
    rows = {}
    for seed in training.PARENTS:
        groups, bishops = forbidden(work, seed, graph, picks[seed])
        for arm in primary.ARMS:
            data.guard(work)
            name = training.tag(seed, 0 if arm == "parent" else 2, arm)
            locked = report["players"][name]
            folder = work / "v64/queen/solves" / name
            check(folder/"solve.json", locked["solve"])
            table = load_table(folder)
            base = root / "test" / name
            receipt = read(check(base / "manifest.json", locked["games"]))
            blocks = (read(check(base / f"games-{i*queen.BLOCK}.json", stamp))
                      for i, stamp in enumerate(receipt["blocks"]))
            rows[seed, arm] = exposures(work, starts, graph, table, chain.from_iterable(blocks), groups, bishops)
    return {k: restrict(rows, k, report["panels"][k]) for k in ("queen", "bishop_wins", "pawn_wins")}


def matchup(work, root, report, a, b, replay):
    path = check(work / "v63/openings/screen.json", queen.SCREEN)
    out = root / "screen" / f"{a}-vs-{b}"
    runs = []
    for seed in training.PARENTS:
        data.guard(work)
        first, second = (training.weights(work, seed, 0 if k == "parent" else 2, k) for k in (a, b))
        folder = out / str(seed)
        if replay and not (folder/"summary.json").exists():
            raise ValueError("Incomplete match")
        if not (folder/"summary.json").exists():
            choose, info = arena.load(second)

            def reply(boards):
                data.guard(work)
                return choose(boards)

            arena._play(first, reply, info, path, folder, 320, RULES)
        runs.append(folder)
    game = arena.aggregate(runs, path, out / "both", group_plies=4)
    if (game["games"] != 384 or game["runs"] != 2 or game["grouped"]["families"] != 49
            or game["cap"] != 320 or game["openings_sha256"] != queen.SCREEN):
        raise ValueError("Different ordinary game screen")
    for seed, run in zip(training.PARENTS, game["by_run"], strict=True):
        for field, arm in (("candidate", a), ("opponent", b)):
            tag = training.tag(seed, 0 if arm == "parent" else 2, arm)
            player = run[field]
            if (run["rules"] != RULES or run["device"] != "cpu" or player["seed"] != seed
                    or player["weights_sha256"] != report["players"][tag]["weights"]):
                raise ValueError("Different policy or opponent")
    summary = {k: game[k] for k in ("wins", "draws", "losses", "incomplete", "games", "score",
                                    "observed_score_bounds", "grouped")}
    summary.update(receipt=digest(out / "both/summary.json"),
                   by_seed=[r["observed_score_bounds"] for r in game["by_run"]])
    print(a, b, summary["observed_score_bounds"], flush=True)
    return summary


def run(work, replay=False):
    data.source.cpu()
    root = work / "v64/retention"
    report = read(check(root / "summary.json", SOURCE))
    subset = sensitivity(work, root, report)
    matches = {a+"-"+b: matchup(work, root, report, a, b, replay) for a, b in PAIRS}
    data.guard(work)
    result = dict(source=SOURCE, script=digest(Path(__file__)), role="exploratory", subset=subset, games=matches,
                  openings=queen.SCREEN, bootstrap_seed=arena.SEED, bootstrap_draws=arena.DRAWS)
    save(root / "extra.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--execute", action="store_true")
    action.add_argument("--replay", action="store_true")
    args = p.parse_args()
    run(args.work.resolve(), args.replay)
