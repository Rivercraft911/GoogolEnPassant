"""Compare the frozen v4 players on one evaluation split, without choosing winners.

From the checkout, after installing the package, use
python -m benchmarks.evaluation.compare RUNS BOARDS MASKS --out report.json
Optionally pass --start OLD_BASE and --puzzles PUZZLES.csv.
"""
import argparse
import json
from pathlib import Path

import mlx.core as mx

from gep.evaluation.evaluate import boards, measure, predict
from gep.models.backbone import count_params
from gep.play import load_player
from gep.evaluation.puzzles import read_puzzles, score
from gep.training.core import digest, save_json

SEEDS = (401, 503, 607)


def policies(root, seed):
    base = root / f"base-{seed}-q4.safetensors"
    cut = json.loads((root / f"cut-{seed}.json").read_text())
    dual = root / f"dual-{seed}.safetensors"
    peer = root / "exchange" / f"peer-{seed}.safetensors"
    manifest = json.loads((root / "exchange/peer-run.json").read_text())
    if (digest(base) != cut["sha256"]["base"] or digest(dual) != cut["sha256"]["dual"]
            or digest(base) != manifest["bases"][manifest["seeds"].index(seed)]
            or digest(peer) != json.loads(peer.with_suffix(".json").read_text())["sha256"]):
        raise ValueError(f"Unexpected weights for seed {seed}")
    yield "base", load_player(base)
    for reads in (2, 1):
        for name, player in (
            ("peer", load_player(base, peer=peer)),
            ("shared", load_player(base, dual=dual, threshold=cut["threshold"])),
        ):
            player.head.rounds = reads
            yield name if reads == 2 else name + "-1", player
    yield "q2", load_player(root / f"base-{seed}-q2.safetensors")


def compare(root, data, labels, start=None, puzzles=None):
    inputs, truth = boards(data, labels)
    puzzle_set = read_puzzles(puzzles) if puzzles else None
    records = []
    choices = {}
    distributions = {}
    initial = None

    def record(seed, name, logits, ref, size):
        result, pick = measure(logits, truth, ref)
        records.append(dict(seed=seed, name=name, params=size, **result))
        return pick

    if start:
        model = load_player(start)
        initial = record(None, "v3", predict(model, inputs)[0], None, count_params(model))
    for seed in SEEDS:
        for name, model in policies(root, seed):
            z = predict(model, inputs)[0]
            reference = initial if name in ("base", "q2") else choices[seed]
            chosen = record(seed, name, z, reference, count_params(model))
            if name == "base":
                choices[seed] = chosen
                distributions[seed] = mx.softmax(z, axis=-1)
                mx.eval(distributions[seed])
            if puzzle_set and name in ("base", "peer", "shared"):
                records[-1]["puzzles"] = score(model, puzzle_set)
            mx.clear_cache()
    for seed in SEEDS:
        pair = [p for other, p in distributions.items() if other != seed]
        z = mx.log(sum(pair) / 2 + 1e-30)
        record(seed, "teachers", z, choices[seed], 2 * 906363)
    z = mx.log(sum(distributions.values()) / 3 + 1e-30)
    record(None, "ensemble", z, initial, 3 * 906363)
    return dict(rows=records, source=digest(data), masks=digest(labels))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("runs", "data", "labels"):
        p.add_argument(arg, type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=Path)
    p.add_argument("--puzzles", type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a fresh output file")
    save_json(args.out, compare(args.runs, args.data, args.labels, args.start, args.puzzles))
