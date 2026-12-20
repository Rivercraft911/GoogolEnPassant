"""Audit the new conversion games and measure retention on matched starts."""
import argparse
from collections import Counter
from pathlib import Path

import chess
import chess.syzygy
import numpy as np

from benchmarks.data import v64_retention as data
from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import v64_queen as queen
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import v64_queen as results
from benchmarks.reporting.v64_queen_misses import first_loss
from benchmarks.training import v64_queen as original, v64_retention as fit

BASE = "77604633b1cc7bfabe865171ec960b72178cfe1bd88c89f5ef52cd35de29c8ac"
ARMS = ("parent", "finish", *data.ARMS)
COUNTS = {"queen": 2048, "bishop_wins": 1024, "pawn_wins": 1024, "bishop_draws": 256, "pawn_draws": 256}


def grid(by_player):
    arrays = {arm: np.asarray([by_player[s, arm] for s in original.PARENTS]) for arm in ARMS}
    n = arrays["parent"].shape[1]
    if not n or any(v.dtype.kind != "b" or v.shape != (2, n) for v in arrays.values()):
        raise ValueError("Missing cases or nonbinary outcomes")
    return dict(starts=n, successes={arm: a.sum(axis=1).tolist() for arm, a in arrays.items()},
                bishop_minus={k: results.paired(arrays["retainB"], arrays[k]) for k in ARMS[:-1]},
                queen_minus_finish=results.paired(arrays["retainQ"], arrays["finish"]),
                finish_minus_parent=results.paired(arrays["finish"], arrays["parent"]))


def gates(panels):
    if set(panels) != set(COUNTS):
        raise ValueError("Incomplete retention panels")
    wins = panels["bishop_wins"]["bishop_minus"]
    base = wins["finish"]
    primary = base["change"] >= .02 and min(base["by_parent"]) > 0 and base["paired_95"][0] > 0
    material = wins["retainQ"]["paired_95"][0] > 0
    retained = {k: v["bishop_minus"]["finish" if k == "queen" else "parent"]["paired_95"][0] > -.02
                for k, v in panels.items()}
    return dict(primary=primary, specific_to_bishop=material, retained=retained,
                passed=primary and material and all(retained.values()))


def validate_starts(work, graph, trained, prior, starts, chosen):
    eligible = set(graph["pool"]) - trained
    if starts["seed"] != data.SEED or starts["exact"] != data.tests(graph, eligible):
        raise ValueError("Changed queen panel")
    test_groups = {int(graph["groups"][r["raw"]]) for r in starts["exact"]}
    wins = {(b, 2): 1024 for b in (False, True)}
    counts = {**wins, **{(b, 0): 256 for b in (False, True)}}
    deny = {data.fp.key(chess.Board(r["fen"])) for r in prior}
    for field, wanted in (("evaluation", counts), ("supply", wins)):
        rows = starts[field]
        if Counter((r["bishop"], r["wdl"]) for r in rows) != wanted:
            raise ValueError("Different pawn panel")
        for row in rows:
            key = data.fp.key(chess.Board(row["fen"]))
            if key in deny:
                raise ValueError("Repeated start across panels")
            deny.add(key)
    allowed = eligible - test_groups
    for lessons in chosen.values():
        for example in lessons["retainQ"]:
            b = chess.Board(example["fen"])
            if graph["groups"][queen.raw_state(b, b.turn)] not in allowed:
                raise ValueError("Queen lesson overlaps a protected case")
    data.guard(work)


def player(work, seed, arm, previous):
    stage = 0 if arm == "parent" else 2
    path = original.weights(work, seed, stage, arm)
    name = original.tag(seed, stage, arm)
    if arm in data.ARMS:
        root = work / "v64/retention"
        plan = read(root / "plan.json")
        if (plan["collection"] != digest(root / "collection.json") or
                plan["trainer"] != digest(Path(fit.__file__))):
            raise ValueError("Different replay protocol")
        prior = original.parent(work, seed)
        for j in (1, 2):
            tag = original.tag(seed, j, arm)
            result = read(root / f"{tag}-result.json")
            inputs = read(check(root / f"{tag}.json", result["inputs"]))
            p = original.weights(work, seed, j, arm)
            check(p, result["weights"])
            meta = read(check(p.with_suffix(".json"), result["model"]))
            if (inputs["plan"] != digest(root / "plan.json") or inputs["name"] != tag or
                    meta["weights_sha256"] != result["weights"] or meta["parent"]["weights_sha256"] != digest(prior)
                    or meta["order"] != inputs["order"] or meta["stage"] != j or meta["arm"] != arm):
                raise ValueError("Unverified sequence of updates")
            prior = p
    else:
        check(path, previous[name]["weights"])
        check(work / f"v64/queen/solves/{name}/solve.json", previous[name]["solve"])
    return stage, name, path


def post_promotion(game, replayed):
    b = chess.Board(game["fen"])
    side = b.turn
    for move in game["line"]:
        if b.turn == side and b.queens and data.fp.key(b) in replayed:
            return True
        b.push_uci(move)
    return False


def measure(work, graph, trained, starts, chosen, player_info, tb, seed, arm, *, replay):
    data.guard(work)
    stage, name, path = player_info
    table = results.check_table(work, graph, seed, stage, arm)
    exact = [bool(table["a"][int(r["black"]), r["raw"]] < data.source.INF) for r in starts["exact"]]
    visit = {data.fp.key(chess.Board(r["fen"])) for rows in chosen.values() for r in rows}
    folder = work / f"v64/retention/test/{name}"
    evaluation = starts["evaluation"]
    if replay:
        manifest = read(folder / "manifest.json")
        for i, stamp in enumerate(manifest["blocks"]):
            check(folder / f"games-{i*queen.BLOCK}.json", stamp)
        if len(manifest["blocks"])*queen.BLOCK != len(evaluation):
            raise ValueError("Incomplete test games")
    games = data.games(work, folder, path, evaluation, tb, data.SEED+2)
    checked = queen.verify(games, evaluation, graph["groups"], trained, table, lambda: data.guard(work))
    scores = {k: [] for k in COUNTS}
    scores["queen"] = exact
    exposure, misses = Counter(), {"pawn_wins": Counter(), "bishop_wins": Counter()}
    for row, game, won in zip(evaluation, games, checked["outcomes"], strict=True):
        key = ("bishop" if row["bishop"] else "pawn") + ("_wins" if row["wdl"] == 2 else "_draws")
        scores[key].append(won)
        if post_promotion(game, visit):
            exposure[key] += 1
        if row["wdl"] == 2 and not won:
            reason = first_loss(row, game, tb)
            if reason == "converted":
                raise ValueError("Mismatched conversion result")
            misses[key][reason] += 1
    if {k: len(v) for k, v in scores.items()} != COUNTS:
        raise ValueError("Different test counts")
    record = dict(weights=digest(path), solve=digest(work / f"v64/queen/solves/{name}/solve.json"),
                  games=digest(folder / "manifest.json"), verified_moves=checked["verified_queen_moves"],
                  terminations=checked["terminations"], replay_exposure=dict(exposure),
                  failures={key: dict(counts) for key, counts in misses.items()})
    print(name, {k: sum(v) for k, v in scores.items()}, flush=True)
    return scores, record


def run(work, *, replay=False):
    data.source.cpu()
    data.guard(work)
    root = work / "v64/retention"
    previous = read(check(Path(__file__).parents[1] / "results/v64-queen.json", BASE))
    graph, trained, prior = data.original(work)
    starts, chosen = fit.inputs(work)
    validate_starts(work, graph, trained, prior, starts, chosen)
    outcomes, reports = {}, {}
    with chess.syzygy.open_tablebase(str(work / "v46/tables")) as tb:
        for seed in original.PARENTS:
            groups = queen.training_groups(work / "v64/queen", seed, 2)
            for arm in ARMS:
                entry = player(work, seed, arm, previous["players"])
                outcomes[seed, arm], reports[entry[1]] = measure(
                    work, graph, groups, starts, chosen[seed], entry, tb, seed, arm, replay=replay)
    panels = {k: grid({p: v[k] for p, v in outcomes.items()}) for k in COUNTS}
    report = dict(reference=BASE, collection=digest(root / "collection.json"), plan=digest(root / "plan.json"),
                  script=digest(Path(__file__)), seeds=list(original.PARENTS), params=982214, rounds=2,
                  updated_positions=8192, replayed=512, test_games=len(reports)*len(starts["evaluation"]),
                  replicates=results.REPLICATES, players=reports, panels=panels, gates=gates(panels))
    save(root / "summary.json", report)
    print(report["gates"], flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--execute", action="store_true")
    action.add_argument("--replay", action="store_true")
    args = p.parse_args()
    run(args.work.resolve(), replay=args.replay)
