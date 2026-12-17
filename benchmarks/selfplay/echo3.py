"""Play complete games with the starting Echo 3 policy and reserve match openings."""

import argparse
from collections import Counter
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.data.game_split import split
from benchmarks.data.trajectories import encode
from benchmarks.evaluation.family_eval import load_checkpoint
from benchmarks.models.echo3 import Echo3
from benchmarks.selfplay.trajectory_arena import play
from gep.training.core import digest, save_json


FEATURES = ("x", "aux", "m", "legal", "history")


def policy(model, *, temperature=0., seed=6001):
    """Return one legal move per board. At zero temperature play greedily."""
    if not 0 <= temperature < np.inf:
        raise ValueError("Invalid temperature")
    rng = np.random.default_rng(seed)

    def choose(boards):
        data, moves = encode(boards)
        logits, _, _ = model(*(mx.array(data[key]) for key in FEATURES))
        scores = np.where(data["legal"], np.asarray(logits), -np.inf)
        if not np.isfinite(scores[data["legal"]]).all():
            raise FloatingPointError("Nonfinite legal move score")
        if temperature:
            # Gumbel-max samples directly from the categorical distribution.
            scores = scores + temperature * rng.gumbel(size=scores.shape)
        return [row[i] for row, i in zip(moves, scores.argmax(axis=1), strict=True)]

    return choose


def generate(parent, openings, out, *, seed=6001, reserve=64, temperature=.85, cap=320):
    if not 0 < temperature < np.inf:
        raise ValueError("Self-play requires a positive finite temperature")
    book = json.loads(openings.read_text())
    lines = [dict(line=b["uci"], opening_plies=len(b["uci"])) for b in book]
    train, test, families = split(lines, seed=seed, holdout=reserve)
    if len(lines) != families["train_families"] + families["dev_families"]:
        raise ValueError("Expected a single opening per family")
    base, info = load_checkpoint(parent, expected="echo")
    mx.random.seed(seed)
    net = Echo3.from_echo(base)
    choose = policy(net, temperature=temperature, seed=seed)
    out.mkdir(parents=True, exist_ok=False)
    games = play((choose, choose), [row["line"] for row in train], cap=cap)
    save_json(out / "games.json", games)
    save_json(out / "openings.json", [row["line"] for row in test])
    report = dict(parent=info, book_sha256=digest(openings), seed=seed, temperature=temperature,
                  cap=cap, sampled_games=len(games), reasons=dict(Counter(g["reason"] for g in games)),
                  results=dict(Counter(g["result"] for g in games)), reserved_openings=len(test),
                  games_sha256=digest(out / "games.json"), openings_sha256=digest(out / "openings.json"))
    save_json(out / "manifest.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "openings", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--seed", type=int, default=6001)
    parser.add_argument("--reserve", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=.85)
    parser.add_argument("--cap", type=int, default=320)
    args = parser.parse_args()
    print(json.dumps(generate(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
