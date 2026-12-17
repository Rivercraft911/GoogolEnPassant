"""Score a fitted grid of pair heads with a single shared neural pass per example."""
import argparse
import json
from pathlib import Path
import time

import mlx.core as mx
import numpy as np

from gep.models.duel import Duel
from gep.evaluation.puzzles import read_puzzles
from gep.training.core import digest, labeled, save_json
from benchmarks.training.pair_sweep import Margins, ROUTES, predict_choices
from .puzzle_cache import load_puzzle_cache


def summarize(scores, development, puzzles, cached, ratings):
    dev_base, dev_trial = development
    puzzle_base, puzzle_trial = puzzles
    hard, expert = ratings >= 1600, ratings >= 2000
    gold = scores.max(1)
    rows = np.arange(len(gold))

    def metrics(d, p):
        hits = scores[rows, d] == gold
        results = cached.grade(p, return_solved=True)
        flags = np.asarray(results["solved_flags"])
        return dict(dev_hits=int(hits.sum()), dev_changes=int((d != dev_base).sum()),
                    solved=int(flags.sum()), hard=int(flags[hard].sum()),
                    expert=int(flags[expert].sum()), puzzle_changes=int((p != puzzle_base).sum()))

    return dict(reference=metrics(dev_base, puzzle_base), n_dev=len(scores),
                n_lines=len(hard), n_hard=int(hard.sum()), n_expert=int(expert.sum()),
                heads={route: [metrics(d, p) for d, p in zip(dev_trial[i], puzzle_trial[i], strict=True)]
                       for i, route in enumerate(ROUTES)})


def evaluate(base, directory, dev, puzzles, cache, pins):
    meta = json.loads((directory / "sweep.json").read_text())
    head_file = directory / "heads.safetensors"
    if (digest(head_file) != meta["sha256"] or digest(base) != meta["inputs"]["base"]
            or list(ROUTES) != meta["routes"]):
        raise ValueError("Mismatched frozen player, head weights or routes")
    heads = Margins(len(meta["grid"]))
    heads.load_weights(str(head_file), strict=True)
    net = Duel.from_workspace(base)
    net.eval()
    heads.eval()
    hashes = dict(dev=digest(dev), puzzles=digest(puzzles), heads=meta["sha256"],
                  base=meta["inputs"]["base"])
    inputs = labeled(dev)
    with np.load(dev, allow_pickle=False) as data:
        scores = data["score"]
    lines = read_puzzles(puzzles)
    ratings = np.array([int(row["Rating"]) for row in lines])
    panel = load_puzzle_cache(puzzles, cache, pins, expected_sha256=hashes["puzzles"])
    if not np.array_equal(panel.names, [row["PuzzleId"] for row in lines]):
        raise ValueError("Wrong puzzle order")
    # Match the 80-slot Duel comparison, including padding and tie handling.
    width = inputs[2].shape[1]
    if int(panel.count.max()) > width:
        raise ValueError("Puzzle move list exceeds development width")
    moves = np.zeros((len(panel.count), width, 2), dtype=np.int32)
    moves[:, :panel.moves.shape[1]] = panel.moves
    puzzle_inputs = [mx.array(a, mx.int32) for a in (panel.pieces, panel.aux, moves)]
    puzzle_inputs.append(mx.array(np.arange(width) < panel.count[:, None]))
    start = time.perf_counter()
    development = predict_choices(net, heads, inputs[:4])
    lines_result = predict_choices(net, heads, puzzle_inputs)
    summary = summarize(scores, development, lines_result, panel, ratings)
    summary.update(sha256=hashes, grid=meta["grid"], columns=meta["columns"],
                   seconds_after_preparation=time.perf_counter() - start)
    return summary, development, lines_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "directory", "dev", "puzzles", "cache", "pins", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output path")
    mx.set_cache_limit(384 * 2**20)
    result, _, _ = evaluate(args.base, args.directory, args.dev, args.puzzles, args.cache, args.pins)
    save_json(args.out, result)
