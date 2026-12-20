"""Replay the Book RL development screen and pair each contrast on identical starts."""
import argparse
from pathlib import Path

import chess
import numpy as np

from benchmarks.data.v64_rl import (BATCH, CAP, DEV, MODELS, PARENT, SEED, WORK, checkpoints,
                                     cpu, dev_lines, guard, output, pinned, stamp)
from benchmarks.data.v64_rl_rollouts import outcome
from benchmarks.evaluation.rev2_matches import (BLOCK, DRAWS, SEED as BOOT, blocks, digest,
                                                 grouped_interval, read, save)
from benchmarks.evaluation.v64_rl import HELD, PANELS, PIN, STARTS, SOURCES, opponents, player_path
from benchmarks.reporting.rev2_comparison import paired
from benchmarks.training.v64_rl import ARMS, ROUNDS
from benchmarks.training.v64_rl_run import batch_source, contract, load_manifest, model_path

MARGINS = {"puzzles": .01, "wins": .02, "draws": .02}
DEV_LABELS = "6d633eaa51492aa8c1e87b8d22e5e069bc3db7ed82421ab5a49f50f9db6f4de0"


def categories(work):
    labels = ["v61-dev"]*128
    directory = work / "v63/openings"
    books = read(pinned(directory / "manifest.json", DEV_LABELS))["books"]
    for subset in ("screen", "final"):
        if books[subset]["sha256"] != DEV[f"v63/openings/{subset}.json"]:
            raise ValueError("Wrong development labels")
        labels.extend(books[subset]["categories"])
    return np.asarray(labels)


def bounds(games):
    """Average both colors on each start. Keep both extremal scores for every cap."""
    if not games or len(games) % 2:
        raise ValueError("Expected paired games")
    scores = np.array(list(map(outcome, games)))
    ranges = np.stack([np.nan_to_num(scores, nan=v) for v in (0., 1.)], axis=1)
    return ranges.reshape(-1, 2, 2).mean(1)


def subtract(a, b):
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("Expected matching lower/upper bounds")
    return a - b[:, ::-1]


def estimate(values, families):
    if not np.isfinite(values).all() or np.any(values[:, 0] > values[:, 1]):
        raise ValueError("Invalid score bounds")
    low, high = values.mean(0).tolist()
    interval = grouped_interval(values, families)["paired_bootstrap_95pct"]
    return dict(mean=low if low == high else None, bounds=[low, high], ci95=interval)


def contrasts(held, families):
    real = subtract(held["online"], held["online-shuffled"])
    stale = subtract(held["stale"], held["stale-shuffled"])
    changes = dict(online_minus_stale=subtract(held["online"], held["stale"]),
                   online_minus_shuffle=real, stale_minus_shuffle=stale,
                   interaction=subtract(real, stale))
    for arm in ARMS:
        changes[arm+"_minus_parent"] = subtract(held[arm], held["parent"])
    return {name: estimate(value, families) for name, value in changes.items()}


def ending_flags(row, starts):
    if row["sha256"] != SOURCES[STARTS] or [g["fen"] for g in row["histories"]] != starts:
        raise ValueError("Wrong ending panel")
    stats = row["summary"]
    if stats["cap"] != 1000 or stats["seed"] != 6002 or stats["incomplete"]:
        raise ValueError("Wrong endgame play rules")
    cases = {"wins": [], "draws": []}
    for g in row["histories"]:
        if len(g["line"]) > 1000 or g["wdl"] not in (0, 2):
            raise ValueError("Invalid ending")
        board, end = chess.Board(g["fen"]), None
        mover = board.turn
        for move in g["line"]:
            if end or not board.push_uci(move):
                raise ValueError("Invalid continuation")
            end = board.outcome(claim_draw=True)
        if not end or (end.result(), end.termination.name) != (g["result"], g["reason"]):
            raise ValueError("Wrong endgame score")
        saved = end.winner == mover or (g["wdl"] == 0 and end.winner is None)
        cases["wins" if g["wdl"] else "draws"].append(saved)
    if (sum(cases["wins"]) != stats["wins_converted"] or sum(cases["draws"]) != stats["draws_saved"]
            or len(cases["wins"]) != 256 or len(cases["draws"]) != 256):
        raise ValueError("Wrong ending counts")
    return cases


def panels(work, folder, weights):
    results = {}
    for panel in ("puzzles", "endings"):
        guard(work)
        data = read(folder / (panel+".json"))
        if data["weights"] != weights or data["stamp"] != stamp(data["record"]):
            raise ValueError("Wrong panel or model")
        results[panel] = data["record"]
    p = results["puzzles"]
    if p["sha256"] != PIN or len(p["puzzles"]) != 10000 or sum(p["puzzles"]) != p["summary"]["solved"]:
        raise ValueError("Wrong tactical cases")
    starts = read(pinned(work / STARTS, SOURCES[STARTS]))
    return dict(puzzles=p["puzzles"], **ending_flags(results["endings"], starts))


def play_result(work, folder, candidate, opponent, lines):
    meta = read(folder / "manifest.json")
    if (meta["candidate"]["weights_sha256"] != candidate
            or meta["opponent"]["weights_sha256"] != opponent
            or meta["opening_order"] != stamp(lines) or meta["books"] != DEV or meta["cap"] != CAP
            or meta["device"] != "cpu" or meta["inference_batch"] != BATCH
            or meta["block_size"] != BLOCK or meta["rules"] !=
            "Greedy first maximum, queen promotions, immediate draw claims, no search"):
        raise ValueError("Wrong opponent, candidate or match rules")
    guard(work)
    games, stats = blocks(folder, lines, meta)
    values = bounds(games)
    np.testing.assert_allclose(values.mean(0), stats["observed_score_bounds"])
    return values, {k: stats[k] for k in ("games", "wins", "draws", "losses", "incomplete")}


def score(work):
    lines = dev_lines(work)
    labels = categories(work)
    if len(labels) != len(lines):
        raise ValueError("Mismatched suite labels")
    families = [checkpoints(line)[4] for line in lines]
    held, panels_by_arm, results = {}, {}, {}
    per_rival = {rival: {} for rival in HELD}
    for name in PANELS:
        folder = output(work) / "eval" / name
        candidate = digest(player_path(work, name))
        panels_by_arm[name] = panels(work, folder, candidate)
        points, matches = {}, {}
        for rival in opponents(name):
            guard(work)
            print("Replaying", name, "vs", rival, flush=True)
            opponent = digest(player_path(work, rival))
            values, totals = play_result(work, folder / rival, candidate, opponent, lines)
            points[rival] = values
            if rival in HELD:
                per_rival[rival][name] = values
            matches[rival] = dict(**totals, **estimate(values, families))
        held[name] = np.mean([points[r] for r in HELD], axis=0)
        results[name] = dict(weights=candidate, scores=matches, held=estimate(held[name], families),
                             solved={k: int(sum(flags)) for k, flags in panels_by_arm[name].items()})
        results[name]["held_by_suite"] = {
            str(tag): dict(starts=int((labels == tag).sum()),
                           bounds=held[name][labels == tag].mean(0).tolist())
            for tag in np.unique(labels)}
        if name != "parent":
            cases = {}
            for k, flags in panels_by_arm[name].items():
                guard(work)
                delta = paired([flags], [panels_by_arm["parent"][k]])
                cases[k] = dict(change=delta["change"], ci95=delta["ci95"])
            results[name]["panels_minus_parent"] = cases
    by_opponent = {rival: contrasts(values, families) for rival, values in per_rival.items()}
    return dict(players=results, changes=contrasts(held, families),
                changes_by_opponent=by_opponent, openings=len(families),
                families=len(set(families)), samples=DRAWS, game_bootstrap_seed=BOOT)


def decision(report):
    online = report["players"]["online"]
    direct, effect = online["scores"]["parent"], report["changes"]
    tests = dict(parent_score=direct["bounds"][0] >= .55, parent_interval=direct["ci95"][0] > .50,
                 beats_stale=effect["online_minus_stale"]["ci95"][0] > 0,
                 beats_shuffle=effect["online_minus_shuffle"]["ci95"][0] > 0,
                 improves_transfer=effect["online_minus_parent"]["bounds"][0] > 0)
    uncertain = []
    for key, margin in MARGINS.items():
        row = online["panels_minus_parent"][key]
        tests[key] = row["change"] >= -margin
        if row["ci95"][0] < -margin <= row["ci95"][1]:
            uncertain.append(key)
    return dict(tests=tests, passed=all(tests.values()), uncertain_margins=uncertain)


def training(work):
    recipe = contract(work)
    base = output(work) / "run"
    if read(base / "contract.json") != recipe:
        raise ValueError("Contract changed")
    n = recipe["plan"]["games_per_round"]
    turns = n*recipe["plan"]["rows_per_game"]
    previous = dict.fromkeys(ARMS, MODELS[PARENT])
    history = []
    for turn in range(1, ROUNDS+1):
        folder = base / f"round-{turn}"
        complete = read(folder / "complete.json")
        data, updates, current = {}, {}, {}
        for arm in ARMS:
            guard(work)
            gen = batch_source(arm, turn)
            path = model_path(work, arm, turn)
            row = load_manifest(path)
            pinned(path.with_name("moves.npz"), row["ledger"])
            if gen not in data:
                data[gen] = read(folder / f"games-{gen}/summary.json")
            stats = data[gen]
            expected = MODELS[PARENT] if gen == "parent" else previous[arm]
            if (stamp(row) != complete[arm] or row["contract"] != stamp(recipe)
                    or row["round"] != turn or row["arm"] != arm or row["generator"] != expected
                    or stats["generator"] != expected or row["previous"] != previous[arm]
                    or stats["histories"] != row["histories"] or stats["games"] != n
                    or row["rows"] != turns or row["steps"]*row["batch"] != turns):
                raise ValueError("Incorrect training lineage, sample count or update count")
            current[arm] = row["weights_sha256"]
            updates[arm] = {k: row[k] for k in ("steps", "rows", "games_used", "drift", "ledger",
                                                "train_s", "fingerprint", "weights_sha256")}
        if turn == 1:
            for suffix in ("", "-shuffled"):
                if updates["online"+suffix]["fingerprint"] != updates["stale"+suffix]["fingerprint"]:
                    raise ValueError("Round one controls differ")
        previous = current
        history.append(dict(round=turn, collections=data, updates=updates))
    return dict(contract=stamp(recipe), plan=recipe["plan"], rounds=history, sample_seed=SEED,
                games=sum(s["games"] for r in history for s in r["collections"].values()),
                plies=sum(s["plies"] for r in history for s in r["collections"].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    work = parser.parse_args().work
    cpu(work)
    trained = training(work)
    report = score(work)
    gate = decision(report)
    summary = dict(training=trained, development=report, gate=gate)
    save(output(work) / "report.json", summary)
    print(report["changes"], gate, flush=True)


if __name__ == "__main__":
    main()
