"""Verify CPU receipts and compare edited targets with both controls and the parent."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_suites import key_at
from benchmarks.data.v64_correct import BASE, cpu, guard, load, root
from benchmarks.evaluation import rev2_matches as games
from benchmarks.evaluation.v64_correct import from_slot, verified
from benchmarks.evaluation.v64_correct_checks import PAIRS, SCREEN, player
from benchmarks.reporting.rev2_comparison import paired
from benchmarks.reporting.v64_correct_audit import score
from benchmarks.training.v64_correct import (ARMS, BATCH, EDITS, PANEL, POSITIONS, RATE, SEEDS,
                                          check_data, training_data)


CONTROLS = ("unedited", "replay", "parent")
LIMITS = {"puzzles": .01, "wins": .02, "draws": .02}


def names(arm):
    return ["parent", "parent"] if arm == "parent" else [f"{arm}-{s}" for s in SEEDS]


def model_receipts(work):
    folder = root(work)
    data = load(folder/"train.npz")
    check_data(data, POSITIONS+EDITS)
    roster = {"parent": player(work, "parent")}
    fits = {}
    for arm in ARMS:
        selected = training_data(data, arm)
        fingerprint = hashlib.sha256(np.ascontiguousarray(selected["target"])).hexdigest()
        for seed in SEEDS:
            tag = f"{arm}-{seed}"
            path = player(work, arm, seed)
            meta = games.read(path.with_suffix(".json"))
            if meta["target_sha256"] != fingerprint:
                raise ValueError("Different target tensor")
            roster[tag] = path
            fits[tag] = {k: meta[k] for k in ("weights_sha256", "order", "target_sha256", "train_s",
                                              "mean_losses", "train_sha256")}
    if len({games.digest(p) for p in roster.values()}) != len(roster):
        raise ValueError("Duplicate outcomes across checkpoints")
    top = data["teacher"][:EDITS].argmax(1)
    new = data["score"][:EDITS].argmax(1)
    rows = np.arange(EDITS)
    mass = data["target"][rows, top] - data["target"][rows, new]
    return roster, dict(parent=BASE, positions=POSITIONS, params=982214, batch=BATCH, rate=RATE,
                        edits=EDITS, mean_mass=float(mass.mean()), seeds=list(SEEDS), fits=fits,
                        train=games.read(folder/"train.json"), development=games.read(folder/"eval.json"))


def contrast(values):
    """Pairs share all openings or case IDs. Keep shuffles together."""
    result = {}
    for other in CONTROLS:
        comp = paired([values[name] for name in names("edited")],
                      [values[name] for name in names(other)])
        result[other] = {key: comp[key] for key in ("reference", "change", "ci95", "by_seed")}
    return dict(edited=comp["candidate"], n=comp["cases"], versus=result)


def panels(work, roster):
    from benchmarks.evaluation import rev2_dev_checks as dev

    output = root(work)/"checks"
    all_values, hashes = {}, {}
    for name, path in roster.items():
        guard(work)
        record = games.read(output/f"{name}.json")
        stats = record["stats"]
        meta = games.read(path.with_suffix(".json"))
        if stats["weights"] != games.digest(path) or stats["metadata"] != dev.stamp(meta):
            raise ValueError("Mismatched model in regression checks")
        identity = {k: stats[k] for k in ("weights", "metadata", "protocol")}
        cases = {}
        for panel in ("ordinary", "puzzles", "endgames"):
            cached = games.read(output/"cache"/dev.stamp(identity)/f"{panel}.json")
            if (cached["record"]["identity"] != identity or cached["record"]["panel"] != panel
                    or dev.stamp(cached["record"]) != cached["sha256"]
                    or cached["sha256"] != stats[panel]["sha256"]):
                raise ValueError("Stale safety record")
            cases.update(cached["record"]["cases"])
        if cases != record["outcomes"]:
            raise ValueError("Inconsistent safety cases")
        hashes[name] = games.digest(output/f"{name}.json")
        all_values[name] = cases
    checks = {}
    for key, n in dict(loss=8192, hits=8192, puzzles=10_000, wins=256, draws=256).items():
        checks[key] = contrast({name: rows[key] for name, rows in all_values.items()})
        if checks[key]["n"] != n:
            raise ValueError("Wrong development suite")
    return dict(receipts=hashes, metrics=checks)


def fresh(work, roster):
    from benchmarks.reporting.rev2_scale_labels import rebuild

    folder = root(work)
    path, choices = folder/"eval.npz", folder/"eval-choices.npz"
    data, moves = load(path), load(choices)
    check_data(data, sum(PANEL))
    spec, rows = verified(folder/"eval-grades")
    if (spec["weights"] != {k: games.digest(v) for k, v in roster.items()}
            or spec["choices"] != games.digest(choices) or spec["sample"] != games.digest(path)
            or spec["budgets"] != [16_384] or spec["ids"] != list(range(sum(PANEL)))):
        raise ValueError("Wrong held-out panel or choices")
    points = {k: np.empty(len(rows)) for k in moves}
    for i, row in enumerate(rows):
        if i % 64 == 0:
            guard(work)
        board = rebuild(data["x"][i], data["aux"][i])
        expected = {k: from_slot(data, i, int(v[i]), board).uci() for k, v in moves.items()}
        if (row["index"] != i or row["row"] != data["source_row"][i]
                or row["choices"] != expected or set(row["grades"]) != set(expected.values())):
            raise ValueError("Misaligned held-out decisions")
        for k, uci in expected.items():
            points[k][i] = score(row["grades"][uci][0])
    subsets = dict(shared=slice(0, PANEL[0]), ordinary=slice(PANEL[0], None))
    result = {}
    for k, group in subsets.items():
        chosen = {name: points[name][group] for name in roster}
        error = {name: np.rint(2000*(points["archive"][group]-values)) >= 200
                 for name, values in chosen.items()}
        agree = {name: moves[name][group] == moves["archive"][group] for name in roster}
        result[k] = dict(score=contrast(chosen), errors=contrast(error), archive_move=contrast(agree))
    return dict(receipt=games.digest(folder/"eval-grades/verified.json"), **result)


def matches(work):
    from benchmarks.training.rev2_study import opening_scores, paired_gain

    screen = check(work/"v63/openings/screen.json", SCREEN)
    groups = [key_at(line, 4) for line in games.book(screen)]
    output = root(work)/"games"
    results, scores = {}, {}
    for a, b in PAIRS:
        guard(work)
        key = f"{a}-vs-{b}"
        paths = [output/f"{key}-{s}" for s in SEEDS]
        for folder, seed in zip(paths, SEEDS, strict=True):
            manifest = games.read(folder/"manifest.json")
            if (manifest["cap"] != 320 or manifest["device"] != "cpu"
                    or manifest["candidate"]["weights_sha256"] != games.digest(player(work, a, seed))
                    or manifest["opponent"]["weights_sha256"] != games.digest(player(work, b, seed))):
                raise ValueError("Unmatched opponents or game rules")
        report = games.aggregate(paths, screen, output/key, group_plies=4)
        if report["grouped"]["families"] != 49 or report["games"] != 384:
            raise ValueError("Incomplete match")
        results[key] = {field: report[field] for field in ("wins", "draws", "losses", "incomplete",
                                                          "observed_score_bounds", "grouped")}
        results[key].update(by_seed=[r["observed_score_bounds"] for r in report["by_run"]],
                            receipts=[r["summary_sha256"] for r in report["by_run"]])
        scores[a, b] = opening_scores(paths, report)
        print(key, report["observed_score_bounds"], report["grouped"]["paired_bootstrap_95pct"], flush=True)
    transfer = {rival: {arm: paired_gain(scores["edited", rival], scores[arm, rival], groups)
                        for arm in ("unedited", "replay")} for rival in ("l1", "pawn")}
    return dict(openings=SCREEN, results=results, transfer=transfer)


def verdict(moves, games_report, safety):
    checks = {}
    for other in ("unedited", "replay"):
        result = games_report["results"][f"edited-vs-{other}"]
        checks[other] = dict(
            direct=result["observed_score_bounds"][0] >= .55 and result["grouped"]["paired_bootstrap_95pct"][0] > .5,
            fewer_errors=moves["shared"]["errors"]["versus"][other]["change"] < 0,
            ordinary=moves["ordinary"]["score"]["versus"][other]["ci95"][1] >= 0,
            transfer=all(games_report["transfer"][opp][other]["bounds"][0] >= 0 for opp in ("l1", "pawn")),
            safety=all(safety["metrics"][k]["versus"][other]["change"] >= -limit for k, limit in LIMITS.items()))
    uncertainty = {other: [k for k, limit in LIMITS.items()
                           if safety["metrics"][k]["versus"][other]["ci95"][0] < -limit]
                   for other in CONTROLS}
    return dict(advance=all(all(check.values()) for check in checks.values()), checks=checks,
                possible_safety_regressions=uncertainty)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    args = p.parse_args()
    cpu()
    work = args.work
    guard(work)
    roster, training = model_receipts(work)
    safety = panels(work, roster)
    moves = fresh(work, roster)
    game_results = matches(work)
    decision = verdict(moves, game_results, safety)
    result = dict(training=training, moves=moves, games=game_results, safety=safety, decision=decision)
    games.save(root(work)/"result.json", result)
    print(decision)


if __name__ == "__main__":
    main()
