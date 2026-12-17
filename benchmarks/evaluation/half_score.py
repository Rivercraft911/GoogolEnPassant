"""Check a frozen half-size player against a matched Pawn checkpoint and its own ablations."""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from gep.evaluation.evaluate import predict
from gep.models.backbone import count_params
from gep.play import load_player
from gep.evaluation.puzzle_slices import read_reference, summarize
from gep.evaluation.puzzles import read_puzzles, score
from gep.evaluation.reply_probe import ReplyProbe
from gep.evaluation.scale_eval import _measure, _paired
from gep.training.core import digest, labeled, save_json


def variants(name, player):
    """Apply reversible interventions, using a new compiled forward for each setting."""
    if name == "compact-reply":
        yield "shared_summaries", ReplyProbe(player, "mean")
        yield "no_correction", ReplyProbe(player, "direct")
    if name == "echo":
        player.use_slots = False
        yield "without_slots", player
        player.rounds = 1
        yield "one_read", player
        player.rounds, player.use_slots = 2, True
        yield "no_correction", ReplyProbe(player, "direct")
    if name != "compact-reply-control":
        player.passes = 1
        yield "one_pass", player
        player.passes = 2


def measure_boards(player, inputs, scores):
    z, = predict(player, inputs[:4])
    result = _measure(z, inputs[4], scores, np.asarray(inputs[3]))
    mx.clear_cache()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=["compact-reply", "echo", "compact-reply-control"])
    for field in ("checkpoint", "pawn", "dev", "puzzles", "reference", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh report path")
    inputs = labeled(args.dev)
    with np.load(args.dev, allow_pickle=False) as file:
        scores = file["score"]
    pawn = load_player(args.pawn, arch="pawn")
    player = load_player(args.checkpoint, arch=args.name)
    size = count_params(player)
    if args.name != "compact-reply-control" and size * 2 > count_params(pawn):
        raise ValueError("Exceeds half the parameters of Pawn")
    hashes = {k: digest(v) for k, v in vars(args).items() if isinstance(v, Path) and k != "out"}
    baseline, ref = measure_boards(pawn, inputs, scores)
    model, predicted = measure_boards(player, inputs, scores)
    report = dict(name=args.name, parameters=size, sha256=hashes,
                  pawn=baseline, dev=model, versus_pawn=_paired(ref, predicted))
    print(args.name, model, report["versus_pawn"], flush=True)
    # Score puzzles before making any changes to the player.
    puzzles = read_puzzles(args.puzzles)
    released = read_reference(args.reference, puzzles)
    result = score(player, puzzles, return_solved=True)
    result.update(summarize(puzzles, result.pop("solved_flags"), released))
    print(args.name, "full solves", result["solved"], "harder solves", result["below_70"]["solved"], flush=True)
    report["puzzles"] = result
    report["ablations"] = {}
    for key, variant in variants(args.name, player):
        metric, decisions = measure_boards(variant, inputs, scores)
        report["ablations"][key] = dict(**metric, versus_intact=_paired(predicted, decisions))
        print(args.name, key, metric, flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    save_json(args.out, report)


if __name__ == "__main__":
    main()
