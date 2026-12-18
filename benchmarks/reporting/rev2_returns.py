"""Replay the V61 return study from six immutable development evaluations.

    python -m benchmarks.reporting.rev2_returns --work ../work --out ../work/v61/summaries/return-games.json

Reads the development book only. No network inference, training or qualification.
"""
import argparse
import hashlib
from pathlib import Path

import chess
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_suites import key_at
from benchmarks.evaluation.rev2_dev_checks import DEV, PUBLIC, SOURCES, STARTS
from benchmarks.evaluation.rev2_matches import DRAWS, SEED, blocks, book, digest, grouped_interval, read, save, summarize
from benchmarks.reporting.rev2_comparison import paired
from gep.evaluation.puzzles import read_puzzles


SEEDS = (6161, 6162)
ARMS = ("terminal", "reply", "shuffled")
BOOK = "481b0e7c2e97c57c1c4b498583ea340b82567f8bce7d5638503a9fd299166539"
DATA = "837d438db5b83ffaf7a8cd839c2ec0ae496d68c19953e41bef5ab923c3056ab9"
TRAINER = "2968f925752046799207a21f4cd5c12595023c3f17221686697bae98b6859ea8"
PARENT = dict(inference="echo", params=469142, seen=61000000, seed=2701,
              weights_sha256="e8350fd38ca6ab681b063b73d93a79d203831cb43d241a40d3c8849853476392",
              metadata_sha256="d52c01a33f462603b8fde464544acb02af9f399fe49b13b08322309ccd499241")
PARENT_PUZZLES = "2902668a550a687c5dab9f80525fef5e8ede3138ed1a9da1b86e2204ca6109b5"
PARENT_ENDINGS = "95e462acf17a3fd9203bd953eee171f3a45bae818790c37adb18a3ba94fffc4b"


def verify_match(manifest, model, metadata, arm):
    # Older manifests omit arm. Each contains the hash of the complete model
    # record, where the arm is mandatory. Never rewrite the stored manifest.
    player = {k: model[k] for k in ("inference", "size", "variant", "passes", "params", "seed",
                                     "positions", "batch", "steps", "weights_sha256")}
    player["metadata_sha256"] = metadata
    if "arm" in manifest["candidate"]:
        player["arm"] = arm
    expected = dict(candidate=player, opponent=PARENT, openings_sha256=BOOK, cap=320,
                    device="cpu", mlx="0.32.5", python_chess="1.11.2", block_size=32,
                    rules="Greedy first maximum, queen promotions, immediate draw claims, no search")
    if model["arm"] != arm or manifest != expected:
        raise ValueError("Wrong model, rival, openings or rules")


def ending_flags(records, starts):
    if [row["fen"] for row in records] != starts:
        raise ValueError("Different endgame starts or order")
    flags = {2: [], 0: []}
    for row in records:
        b = chess.Board(row["fen"])
        mover = b.turn
        end = None
        if len(row["line"]) > 200:
            raise ValueError("Game exceeds the common endgame cap")
        for uci in row["line"]:
            if end or not b.push_uci(uci):
                raise ValueError("Move after termination or null move")
            end = b.outcome(claim_draw=True)
        if not end or (end.result(), end.termination.name) != (row["result"], row["reason"]):
            raise ValueError("Wrong endgame result")
        flags[row["wdl"]].append(end.winner == mover or (row["wdl"] == 0 and end.winner is None))
    return dict(wins=flags[2], draws=flags[0])


def game_scores(games):
    scores = []
    for g in games:
        white = g["candidate_white"]
        if g["result"] == "*":
            raise ValueError("Incomplete V61 match")
        scores.append({"1-0": int(white), "0-1": int(not white), "1/2-1/2": .5}[g["result"]])
    return np.array(scores).reshape(-1, 2).mean(1)


def lift(candidate, control, families):
    """Subtract scores against the same rival within shuffle and opening."""
    a, b = np.asarray(candidate), np.asarray(control)
    if a.shape != b.shape or a.shape != (2, len(families)):
        raise ValueError("Expected two paired shuffles")
    delta = a - b
    grouped = grouped_interval(np.repeat(delta.mean(0)[:, None], 2, axis=1), families)
    return dict(change=float(delta.mean()), by_seed=delta.mean(1).tolist(), ci95=grouped["paired_bootstrap_95pct"])


def collect(root, arm, seed, data, lines, starts, wdl, ratings):
    folder = root / "runs/returns" / f"blunder-{arm}-{seed}"
    path = root / "matches/returns" / f"{arm}-{seed}"
    model = read(folder / "model.json")
    order = np.random.default_rng(seed).permutation(data["rows"]).astype(np.int32)
    expected = dict(inference="rev2", size="blunder", variant="echo", passes=2, params=PARENT["params"],
                    parent=PARENT, seed=seed, arm=arm, batch=128, steps=4166, optimizer="adam", rate=.00001,
                    positions=data["rows"], temperature=.65, precision="fp32", device="cpu", mlx="0.32.5",
                    script=TRAINER, train_sha256=data["steps_sha256"], order=hashlib.sha256(order.tobytes()).hexdigest(),
                    audit=dict(actions=data["rows"], mismatches=0, max_distance=0.))
    if any(model.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Wrong training record for {folder.name}")
    sha = model["weights_sha256"]
    check(folder / "model.safetensors", sha)
    manifest = read(path / "manifest.json")
    verify_match(manifest, model, digest(folder / "model.json"), arm)
    games, match = blocks(path, lines, manifest)
    if game_scores(games).mean() != match["score"]:
        raise ValueError("Inconsistent game scores")
    ordinary, public, late = (read(folder / name) for name in ("ordinary.json", "public.json", "dev-late.json"))
    flags = np.load(check(folder / "public.npy", public["flags"]), allow_pickle=False)
    if (any(r["weights"] != sha for r in (ordinary, public, late)) or ordinary["data"] != SOURCES[DEV]
            or flags.dtype != bool or flags.shape != (10000,) or public["total"] != len(flags)
            or public["solved"] != flags.sum()
            or public["hard"] != flags[ratings >= 1600].sum() or public["expert"] != flags[ratings >= 2000].sum()
            or late["starts"] != SOURCES[STARTS] or late["stats"]["seed"] != 6002 or late["stats"]["cap"] != 1000
            or late["stats"]["incomplete"] or [r["wdl"] for r in late["rows"]] != wdl):
        raise ValueError("Wrong panel, weights or counts")
    outcomes = ending_flags(late["rows"], starts)
    wins, draws = sum(outcomes["wins"]), sum(outcomes["draws"])
    if (wins, draws) != (late["stats"]["wins_converted"], late["stats"]["draws_saved"]):
        raise ValueError("Endgame totals differ")
    info = dict(seed=seed, weights=sha, score=match["score"], match_sha256=digest(path / "summary.json"),
                ordinary=ordinary["dev"], puzzles=public["solved"], first=public["first"],
                hard=public["hard"], expert=public["expert"], wins=wins, draws=draws)
    return info, games, dict(**outcomes, puzzles=flags), ordinary["parent"]


def grade(work):
    root = work / "v61"
    parent = check(work.parent / "releases/v1.0.0/blunder.safetensors", PARENT["weights_sha256"])
    check(parent.with_suffix(".json"), PARENT["metadata_sha256"])
    data = read(check(root / "data/steps/manifest.json", DATA))
    check(root / "data/steps/steps.npz", data["steps_sha256"])
    lines = book(check(root / "openings/dev.json", BOOK))
    families = [key_at(line, 4) for line in lines]
    starts = read(check(work / STARTS, SOURCES[STARTS]))
    records = read(check(work / "v60/extra/blunder.json", PARENT_ENDINGS))
    wdl = [r["wdl"] for r in records]
    reference = ending_flags(records, starts)
    check(work / DEV, SOURCES[DEV])
    puzzles = read_puzzles(check(work / PUBLIC, SOURCES[PUBLIC]))
    ratings = np.array([int(row["Rating"]) for row in puzzles])
    archive = work / "v27/bench/runs/echo-2701-61000000"
    if read(archive / "model.json")["sha256"] != digest(parent):
        raise ValueError("Wrong parent puzzle model")
    with np.load(check(archive / "choices.npz", PARENT_PUZZLES), allow_pickle=False) as ref:
        np.testing.assert_array_equal(ref["puzzle_id"], [r["PuzzleId"] for r in puzzles])
        reference["puzzles"] = ref["solved"]

    result = dict(parent=PARENT, training=DATA, script=TRAINER, openings=BOOK, families=len(set(families)),
                  family_plies=4, bootstrap_draws=DRAWS, bootstrap_seed=SEED,
                  positions=data["rows"], branches=data["branches"], single_move=data["single_move"],
                  groups={}, parent_panels={k: int(sum(v)) for k, v in reference.items()})
    points = {}
    for arm in ARMS:
        runs = [collect(root, arm, seed, data, lines, starts, wdl, ratings) for seed in SEEDS]
        info, games, outcomes, ordinary = zip(*runs)
        if any(result.setdefault("parent_ordinary", d) != d for d in ordinary):
            raise ValueError("Ordinary parent scores differ")
        pooled = summarize(games, families=families)
        points[arm] = [game_scores(g) for g in games]
        match = {k: pooled[k] for k in ("wins", "draws", "losses", "games", "score")}
        match["ci95"] = pooled["grouped"]["paired_bootstrap_95pct"]
        panels = {k: paired([r[k] for r in outcomes], [v, v]) for k, v in reference.items()}
        result["groups"][arm] = dict(shuffles=list(info), match=match, vs_parent=panels)
        print(arm, match, flush=True)
    if len({r["weights"] for group in result["groups"].values() for r in group["shuffles"]}) != 6:
        raise ValueError("Repeated weights")
    result["terminal_gain"] = {arm: lift(points["terminal"], points[arm], families) for arm in ARMS[1:]}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = grade(args.work.resolve())
    args.out.parent.mkdir(exist_ok=True, parents=True)
    save(args.out, report)
    print(report["terminal_gain"])
