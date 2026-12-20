"""Recheck exact KQvK guarantees, matched pawn conversions and predeclared gates."""
import argparse
from collections import Counter
from pathlib import Path

import chess
import chess.syzygy
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.data.v64_queen import INF, PARENTS, SEED, guard, load_data
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.evaluation.v64_queen import BLOCK, SCREEN, completed, raw_state, training_groups, verify, witness
from benchmarks.evaluation.v64_queen_solve import load_table, solved
from benchmarks.training.v64_queen import ARMS, tag, weights

REPLICATES = 20_000
CONTROLS = ("parent", "distance", "ordinary", "wdl", "subset")


def paired(candidate, rival):
    """Average both fitted pairs before resampling whole starts via their multiplicities."""
    if candidate.shape != rival.shape or candidate.ndim != 2 or candidate.shape[0] != len(PARENTS):
        raise ValueError("Expected aligned outcomes for each parent")
    delta = candidate.astype(float) - rival.astype(float)
    means = delta.mean(axis=0)
    values, counts = np.unique(means, return_counts=True)
    rng = np.random.default_rng(SEED+2)
    frequencies = rng.multinomial(len(means), counts/len(means), REPLICATES)
    draws = (frequencies * values[None, :]).sum(axis=1) / len(means)
    return dict(change=float(means.mean()), by_parent=delta.mean(1).tolist(),
                gains=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                paired_95=np.quantile(draws, [.025, .975]).tolist())


def grid(results):
    data = {k: np.asarray(v, bool) for k, v in results.items()}
    totals = {k: a.sum(axis=1).tolist() for k, a in data.items()}
    effects = {k: paired(data["finish"], data[k]) for k in CONTROLS}
    return dict(roots=data["finish"].shape[1], successes=totals, finish_minus=effects)


def gates(exact, transfer):
    target = exact["finish_minus"]
    effect = target["distance"]
    queen = (effect["change"] >= .02 and min(effect["by_parent"]) > 0 and effect["paired_95"][0] > 0
             and all(x["change"] > 0 for x in target.values()))
    wins, draws = (transfer[f"pawn_{key}"]["finish_minus"] for key in ("wins", "draws"))
    pawn = all(wins[k]["change"] >= .02 and min(wins[k]["by_parent"]) > 0 and draws[k]["change"] >= -.02
               for k in ("distance", "ordinary"))
    return dict(queen_pass=queen, transfer_pass=pawn, screen=queen or pawn)


def check_table(work, graph, seed, stage, arm):
    name = tag(seed, stage, arm)
    folder = work / "v64/queen/solves" / name
    info, config = read(folder / "solve.json"), read(folder / "plan.json")
    if (info["plan"] != digest(folder / "plan.json")
            or config["player"]["weights_sha256"] != digest(weights(work, seed, stage, arm))):
        raise ValueError("Unverified solve")
    table = load_table(folder)
    rebuilt = solved(graph, table["action"], lambda: guard(work))
    if not all(np.array_equal(table[k], v) for k, v in rebuilt.items()):
        raise ValueError("Corrupt or stale reachability table")
    return table


def exposure(graph, action, trained):
    """Can any legal defense reach a training family within 98 plies?

    Start with every orientation of every training root. Reverse a full turn
    per step. The shortest such path does not repeat a state. Index -1 is the
    same false sentinel for capture and for padding.
    """
    hit = np.r_[np.isin(graph["groups"], list(trained)), False]
    for _ in range(49):
        enters = hit[graph["defend"]].any(1)
        new = hit | enters[action]
        if np.array_equal(hit, new):
            break
        hit = new
    return hit


def continuation_changes(table, parent):
    """How often does the guarantee change despite an identical first move?"""
    changed = table["action"] != parent["action"]
    now, before = table["a"] < INF, parent["a"] < INF
    status = dict(action_changes=changed, gained_with_same_move=now & ~before & ~changed,
                  broken_with_same_move=~now & before & ~changed)
    return {key: value.sum(1).tolist() for key, value in status.items()}


def audit_rows(work, graph, rows, table):
    """Check every target via actual legal pushes and an independent Syzygy WDL lookup."""
    count = 0
    with chess.syzygy.open_tablebase(str(work / "v46/tables")) as tb:
        for row in rows:
            guard(work)
            board = chess.Board(row["fen"])
            side, color = board.turn, int(not board.turn)
            raw = raw_state(board, side)
            if (raw != row["raw"] or graph["groups"][raw] != row["group"]
                    or table["a"][color, raw] != INF or tb.probe_wdl(board) != 2):
                raise ValueError("Training position was not a missed win")
            targets = dict(wdl=[], finish=[], distance=[])
            for move in board.legal_moves:
                board.push(move)
                child = raw_state(board, side)
                if tb.probe_wdl(board) == -2:
                    targets["wdl"].append(move.uci())
                if table["d"][color, child] < INF-1:
                    targets["finish"].append(move.uci())
                if graph["optimal_d"][child]+1 == graph["optimal_a"][raw]:
                    targets["distance"].append(move.uci())
                if table["action"][color, raw] == child and move.uci() != row["current"]:
                    raise ValueError("Old policy move mismatch")
                board.pop()
                count += 1
            if (any(sorted(v) != row[k] for k, v in targets.items())
                    or not set(row["subset"]) <= set(row["wdl"])
                    or len(set(row["subset"])) != len(row["finish"])):
                raise ValueError("Illegal or mismatched label")
    return count


def measure(work, root, graph, seed, stage, arm, parent, raw, colors):
    name = tag(seed, stage, arm)
    folder = root / "solves" / name
    table = check_table(work, graph, seed, stage, arm)
    actual = table["a"] < INF
    previous = parent["a"] < INF if parent is not None else actual
    panel, earlier = actual[colors, raw], previous[colors, raw]
    # Follow an adversarial legal witness for a fixed random subset in every fit.
    trials = np.random.default_rng(SEED+3).choice(len(raw), 64, replace=False)
    ends = Counter()
    for i in trials:
        guard(work)
        ends[witness(raw[i], colors[i], table)] += 1
    report = read(folder / "solve.json")
    wdl_errors = (graph["optimal_a"] < INF) & (graph["optimal_d"][table["action"]] == INF)
    stats = dict(solve=digest(folder / "solve.json"), weights=read(folder / "plan.json")["player"]["weights_sha256"],
                 wins=actual.sum(1).tolist(), gained=(actual & ~previous).sum(1).tolist(),
                 broken=(previous & ~actual).sum(1).tolist(), ties=report["ties"], witnesses=dict(ends),
                 immediate_wdl_errors=wdl_errors.sum(1).tolist(),
                 holdout_wins=int(panel.sum()), holdout_gained=int((panel & ~earlier).sum()),
                 holdout_broken=int((earlier & ~panel).sum()))
    if parent is not None:
        stats.update(continuation_changes(table, parent))
    return stats, panel, table


def pawn_report(work, starts, graph, name, trained, table):
    folder = work / "v64/queen/transfer" / name
    result = read(folder / "results.json")
    checked = read(folder / "plan.json")
    if (result.pop("plan") != digest(folder / "plan.json")
            or checked["solve"] != digest(work / "v64/queen/solves" / name / "solve.json")):
        raise ValueError("Wrong transfer results")
    games = []
    for i in range(0, len(starts), BLOCK):
        games.extend(read(folder / f"games-{i}.json"))
    if verify(games, starts, graph["groups"], trained, table, lambda: guard(work)) != result:
        raise ValueError("Incorrect transfer outcomes")
    return result


def report(work):
    guard(work)
    root = work / "v64/queen"
    n = completed(root)
    data = root / "data"
    meta = read(data / "manifest.json")
    raw_input = read(check(data / "queens.json", meta["files"]["queens.json"]))
    starts = read(check(data / "pawns.json", meta["files"]["pawns.json"]))
    raw = np.asarray([x["raw"] for x in raw_input])
    colors = np.asarray([int(x["black"]) for x in raw_input])
    graph = load_data(work)
    queen_groups = graph["groups"][raw]
    if len(np.unique(queen_groups)) != 2048 or np.isin(queen_groups, graph["pool"]).any():
        raise ValueError("Contaminated queen panel")
    training = []
    for stage in range(1, min(2, n+1)+1):
        directory = root / f"round{stage}"
        spec = read(directory / "plan.json")
        stage_stats = {}
        for seed in PARENTS:
            if not spec["count"]:
                continue
            rows = read(check(directory / f"{seed}.json", spec["rows"][str(seed)]))
            policy = load_table(root / "solves" / tag(seed, stage-1, "finish"))
            stage_stats[str(seed)] = dict(
                checked_moves=audit_rows(work, graph, rows, policy),
                mean_targets={k: float(np.mean([len(r[k]) for r in rows])) for k in ARMS if k != "ordinary"},
                disjoint=sum(not set(r["finish"]).intersection(r["distance"]) for r in rows))
        training.append(dict(plan=digest(directory / "plan.json"), count=spec["count"],
                             opportunity=spec["probes"], selected=stage_stats))
    result = dict(data=meta, rounds=n, parents=list(PARENTS), parameters=982214, training=training,
                  extra_positions=8*sum(x["count"] for x in training), replicates=REPLICATES, seed=SEED+2,
                  reporter=digest(Path(__file__)))
    if not n:
        return dict(**result, screen=False)
    tags = np.array([("bishop" if r["bishop"] else "pawn") + ("_wins" if r["wdl"] == 2 else "_draws")
                     for r in starts])
    arms = ("parent", *ARMS)
    scores = {k: [] for k in arms}
    transfers = {k: [] for k in arms}
    untouched = np.ones(len(raw), dtype=bool)
    solves, games = {}, {}
    families = {seed: training_groups(root, seed, n) for seed in PARENTS}
    result["shared_training_families"] = len(set.intersection(*families.values()))
    for seed in PARENTS:
        trained = families[seed]
        parent = None
        for stage in range(n+1):
            for arm in (ARMS if stage else ("parent",)):
                guard(work)
                name = tag(seed, stage, arm)
                detail, status, table = measure(work, root, graph, seed, stage, arm, parent, raw, colors)
                solves[name] = detail
                if not stage:
                    parent = table
                elif stage != n:
                    continue
                if arm in ("finish", "distance", "parent"):
                    visited = np.zeros(len(raw), dtype=bool)
                    for color in (0, 1):
                        if not color or not np.array_equal(table["action"][0], table["action"][1]):
                            hit = exposure(graph, table["action"][color], trained)
                        subset = colors == color
                        visited[subset] = hit[raw[subset]]
                    detail["possible_training_visits"] = int(visited.sum())
                    untouched &= ~visited
                scores[arm].append(status)
                info = pawn_report(work, starts, graph, name, trained, table)
                transfers[arm].append(info.pop("outcomes"))
                overlap = np.asarray(info.pop("training_visits"))
                games[name] = dict(**info, reached_training_family={t: int(overlap[tags == t].sum())
                                                                    for t in sorted(set(tags))})
    exact = grid(scores)
    transfer = {t: grid({k: np.asarray(vals)[:, tags == t] for k, vals in transfers.items()})
                for t in sorted(set(tags))}
    sensitivity = dict(roots=int(untouched.sum()),
                       successes={k: np.asarray(scores[k])[:, untouched].sum(1).tolist()
                                  for k in ("finish", "distance", "parent")})
    return dict(**result, players=solves, games=games, exact=exact, transfer=transfer,
                no_reachable_training_family=sensitivity, **gates(exact, transfer))


def publish(work, destination):
    grade = report(work)
    if grade["screen"]:
        root = work / "v64/queen/screen"
        matches = {}
        for arm in ("distance", "ordinary", "parent"):
            summary = read(root / arm / "summary.json")
            if summary["openings_sha256"] != SCREEN or summary["games"] != 384:
                raise ValueError("Wrong match screen")
            matches[arm] = {k: summary[k] for k in ("score", "grouped", "wins", "draws", "losses", "incomplete")}
        grade["matches"] = matches
    save(destination, grade)
    print(destination, "completed", grade["rounds"], "rounds, screen", grade["screen"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    publish(args.work, args.out)
