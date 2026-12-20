"""Play fresh pawn endings with the final queen-study players and verify every finish."""
import argparse
from collections import Counter
from pathlib import Path

import chess
import chess.syzygy

from benchmarks.data.queen_distance import board_at
from benchmarks.data.rev2_cache import check
from benchmarks.data.v64_queen import INF, PARENTS, SEED, cpu, guard, load_data
from benchmarks.evaluation.conversion import evaluate
from benchmarks.evaluation.rev2_matches import _play, aggregate, digest, load, read, save
from benchmarks.evaluation.v64_queen_solve import load_table
from benchmarks.training.v64_queen import ARMS, tag, weights

SCREEN = "b2ef64ad28677092159d67fbdbe24a27c8b00d7de321d8750916cb09ae2eacc3"
CAP = 240
BLOCK = 64


def completed(root):
    for stage in (1, 2):
        spec = read(root / f"round{stage}/plan.json")
        if spec["stage"] != stage:
            raise ValueError("Different update round")
        if not spec["count"]:
            return stage-1
    return 2


def training_groups(root, seed, stage):
    result = set()
    for i in range(1, stage+1):
        previous = root / f"round{i}"
        spec = read(previous / "plan.json")
        rows = read(check(previous / f"{seed}.json", spec["rows"][str(seed)]))
        groups = {r["group"] for r in rows}
        if len(groups) != spec["count"] or groups & result:
            raise ValueError("Repeated training family")
        result.update(groups)
    return result


def raw_state(board, side):
    """Map KQvK to the learned attacker's perspective even on a defending turn."""
    xor = 0 if side else 56
    return (((board.king(side) ^ xor)*64 + (chess.msb(board.queens) ^ xor))*64
            + (board.king(not side) ^ xor))


def witness(raw, color, table):
    """Play out one exact claim with a legal worst defense and a history-aware referee."""
    b = board_at(raw, True)
    if color:
        b = b.mirror()
    attacker = b.turn
    promised = table["a"][color, raw]
    for ply in range(INF+1):
        end = b.outcome(claim_draw=True)
        if end:
            if promised < INF:
                if end.winner != attacker or ply != promised:
                    raise ValueError("Wrong certified mate length")
            elif end.winner is not None:
                raise ValueError("A failing attack has no drawing witness")
            return end.termination.name
        if b.turn == attacker:
            target = table["action"][color, raw_state(b, attacker)]
            for move in b.legal_moves:
                b.push(move)
                if raw_state(b, attacker) == target:
                    break
                b.pop()
            else:
                raise ValueError("Illegal chosen successor")
        else:
            def remaining(move):
                b.push(move)
                rank = table["a"][color, raw_state(b, attacker)] if b.queens else INF
                b.pop()
                return rank

            b.push(max(b.legal_moves, key=remaining))
    raise ValueError("Missing automatic draw claim")


def verify(games, starts, groups, trained, table, stop=lambda: None):
    """Replay from complete histories, auditing all observed queen-policy decisions."""
    outcomes, exposures, kinds = [], [], Counter()
    certified = checked = 0
    for game, row in zip(games, starts, strict=True):
        stop()
        if game["fen"] != row["fen"] or game["wdl"] != row["wdl"]:
            raise ValueError("Different start")
        board = chess.Board(row["fen"])
        side, seen, guaranteed = board.turn, False, False
        color = int(not side)
        result = None
        for move in game["line"]:
            if result is not None:
                raise ValueError("Move after termination")
            queen = bool(board.queens) and board.occupied.bit_count() == 3
            attack = queen and board.turn == side
            if attack:
                before = raw_state(board, side)
                seen |= int(groups[before]) in trained
            played = board.push_uci(move)
            if not played or played.promotion not in (None, chess.QUEEN):
                raise ValueError("Unexpected move")
            if attack:
                checked += 1
                if table["action"][color, before] != raw_state(board, side):
                    raise ValueError(f"Observed move differs from solved policy on {before}")
            if played.promotion and board.occupied.bit_count() == 3:
                if board.halfmove_clock or board.turn == side:
                    raise ValueError("Unexpected promotion history")
                guaranteed = table["d"][color, raw_state(board, side)] < INF
            result = board.outcome(claim_draw=True)
        actual = (result.result(), result.termination.name) if result else ("*", "PLY_LIMIT")
        if actual != (game["result"], game["reason"]) or len(game["line"]) > CAP:
            raise ValueError("Unverifiable termination")
        if not result and len(game["line"]) != CAP:
            raise ValueError("Prematurely stopped")
        if guaranteed and (not result or result.winner != side):
            raise ValueError("A certified post-promotion win did not convert")
        certified += int(guaranteed)
        kinds[actual[1]] += 1
        outcomes.append(bool(result and (result.winner == side or (row["wdl"] == 0 and result.winner is None))))
        exposures.append(seen)
    return dict(outcomes=outcomes, training_visits=exposures, verified_queen_moves=checked,
                certified_at_promotion=certified, terminations=dict(kinds))


def transfer(work, graph, seed, stage, arm, trained, starts, tb):
    import mlx.core as mx
    stop = lambda: guard(work)
    stop()
    root = work / "v64/queen"
    name = tag(seed, stage, arm)
    folder = root / "transfer" / name
    folder.mkdir(parents=True, exist_ok=True)
    tables = root / "solves" / name
    path = weights(work, seed, stage, arm)
    choose, meta = load(path)
    if read(tables / "plan.json")["player"]["weights_sha256"] != meta["weights_sha256"]:
        raise ValueError("Wrong frozen policy for transfer")
    table = load_table(tables)
    plan = dict(player=meta, solve=digest(tables / "solve.json"), starts=digest(root / "data/pawns.json"),
                evaluator=digest(Path(__file__)), opponent=digest(Path(__file__).with_name("conversion.py")),
                seed=SEED+1, cap=CAP, block=BLOCK, device="cpu", mlx=mx.__version__, python_chess=chess.__version__)
    save(folder / "plan.json", plan)

    def player(boards):
        stop()
        return choose(boards)

    games = []
    for first in range(0, len(starts), BLOCK):
        stop()
        file = folder / f"games-{first}.json"
        if not file.exists():
            rows = starts[first:first+BLOCK]
            records = []
            evaluate(player, [r["fen"] for r in rows], tb, seed=SEED+1, cap=CAP, records=records)
            save(file, records)
        games.extend(read(file))
    report = verify(games, starts, graph["groups"], trained, table, stop)
    save(folder / "results.json", dict(**report, plan=digest(folder / "plan.json")))
    print(name, sum(report["outcomes"]), "of", len(starts), "objectives met",
          report["terminations"], flush=True)


def run(work):
    cpu()
    guard(work)
    root = work / "v64/queen"
    graph = load_data(work)
    stage = completed(root)
    if not stage:
        print("Insufficient correction signal to fit any arm.", flush=True)
        return
    meta = read(root / "data/manifest.json")
    starts = read(check(root / "data/pawns.json", meta["files"]["pawns.json"]))
    with chess.syzygy.open_tablebase(str(work / "v46/tables")) as tb:
        for seed in PARENTS:
            groups = training_groups(root, seed, stage)
            if not groups.issubset(set(graph["pool"])):
                raise ValueError("Training family outside the screened pool")
            for arm in ("parent", *ARMS):
                transfer(work, graph, seed, 0 if arm == "parent" else stage, arm, groups, starts, tb)


def screen(work):
    cpu()
    from benchmarks.reporting.v64_queen import report
    root = work / "v64/queen"
    grade = report(work)
    if not grade["screen"]:
        print("Unrestricted screening gate did not pass.", flush=True)
        return
    stage = grade["rounds"]
    openings = check(work / "v63/openings/screen.json", SCREEN)
    for control in ("distance", "ordinary", "parent"):
        folders = []
        for seed in PARENTS:
            guard(work)
            rival = weights(work, seed, 0 if control == "parent" else stage, control)
            candidate = weights(work, seed, stage, "finish")
            decide, meta = load(rival)

            def player(boards):
                guard(work)
                return decide(boards)

            dest = root / "screen" / f"{control}-{seed}"
            _play(candidate, player, meta, openings, dest, 320,
                  "Greedy first maximum, queen promotions, immediate draw claims, no search")
            folders.append(dest)
        guard(work)
        summary = aggregate(folders, openings, root / "screen" / control, group_plies=4)
        print(control, summary["score"], summary["grouped"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--screen", action="store_true")
    args = p.parse_args()
    if args.screen:
        screen(args.work)
    else:
        run(args.work)
