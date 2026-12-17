r"""Score a scale-screen checkpoint on public puzzles or paired games.

    python -m benchmarks.evaluation.family_eval --weights model.safetensors \
        --puzzles puzzles.csv --opponent rival.safetensors --openings book.json --out results

Each checkpoint needs its matching JSON training record. The opening book is
a JSON list of objects with a "uci" array, as in benchmarks.selfplay.half_arena.
"""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from gep.evaluation import puzzle_slices, puzzles


def load_checkpoint(path, expected=None):
    """Tensor shapes alone cannot distinguish one pass from two passes."""
    from benchmarks.training.scale_screen import MODELS, PREFIX
    from gep.models.backbone import count_params
    from gep.training.core import digest

    sidecar = path.with_suffix(".json")
    info = json.loads(sidecar.read_text())
    # A staged run can still be using its one-pass prefix.
    trained = info.get("model")
    name = info.get("inference", trained)
    if not isinstance(name, str) or (name != "rev2" and name not in MODELS):
        raise ValueError(f"Missing or unknown inference policy in {sidecar.name}")
    if trained is not None and trained != name and PREFIX.get(trained) != name:
        raise ValueError(f"Training model {trained} conflicts with inference policy {name}")
    if expected is not None and expected != name:
        raise ValueError(f"Expected {expected}, checkpoint uses {name}")
    seen = info.get("seen", info.get("positions"))
    if type(seen) is not int or seen <= 0:
        raise ValueError("Expected a positive training position count")
    fingerprint = digest(path)
    if fingerprint != info.get("weights_sha256", info.get("weights")):
        raise ValueError(f"Checkpoint digest mismatch for {path.name}")
    if name == "rev2":
        from benchmarks.training.rev2 import load_model
        if not all(key in info for key in ("inference", "variant", "size", "params", "passes", "weights_sha256")):
            raise ValueError("Incomplete Rev 2 record")
        model = load_model(path)
        identity = {k: info[k] for k in ("size", "variant", "passes")}
    else:
        model = MODELS[name]()
        model.load_weights(str(path), strict=True)
        identity = {}
    model.eval()
    size = count_params(model)
    if size != info.get("params"):
        raise ValueError(f"Parameter count mismatch for {path.name}")
    return model, dict(**identity, inference=name, params=size, seen=seen, seed=info.get("seed"),
                       weights_sha256=fingerprint, metadata_sha256=digest(sidecar))


def score_puzzles(player, rows, reference=None):
    result = puzzles.score(player, rows, return_solved=True)
    solved = np.asarray(result.pop("solved_flags"))
    result.update(puzzle_slices.summarize(rows, solved, reference))
    rating = np.array([int(row["Rating"]) for row in rows])
    for key, floor in (("hard", 1600), ("expert", 2000)):
        mask = rating >= floor
        result[key] = dict(min_rating=floor, total=int(mask.sum()), solved=int(solved[mask].sum()))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--name", help="Check that the recorded inference policy matches this name")
    parser.add_argument("--puzzles", type=Path, help="Public ChessBench CSV")
    parser.add_argument("--reference", type=Path, help="Released Pawn puzzle outcomes CSV")
    parser.add_argument("--opponent", type=Path, help="Opponent weights with a JSON training record")
    parser.add_argument("--openings", type=Path)
    parser.add_argument("--pairs", type=int, default=64)
    parser.add_argument("--cap", type=int, default=240, help="Maximum plies after each opening")
    parser.add_argument("--out", type=Path, required=True, help="New results directory")
    args = parser.parse_args(argv)
    if not args.puzzles and not args.opponent:
        parser.error("Supply --puzzles, --opponent with --openings, or both")
    if bool(args.opponent) != bool(args.openings) or (args.reference and not args.puzzles):
        parser.error("Pair --opponent with --openings and --reference with --puzzles")
    if args.out.exists() or args.pairs < 1 or args.cap < 1:
        parser.error("Choose a fresh directory and positive counts")

    with mx.stream(mx.cpu):
        from benchmarks.selfplay import half_arena
        from gep.training.core import digest, save_json

        player, candidate = load_checkpoint(args.weights, args.name)
        report = dict(candidate=candidate, device="cpu")
        if args.opponent:
            opponent, report["opponent"] = load_checkpoint(args.opponent)
            starts = half_arena.read_openings(args.openings, args.pairs)
        if args.puzzles:
            rows = puzzles.read_puzzles(args.puzzles)
            ref = puzzle_slices.read_reference(args.reference, rows) if args.reference else None
            report["puzzles"] = score_puzzles(player, rows, ref)
            report["puzzles"]["csv_sha256"] = digest(args.puzzles)
            if args.reference:
                report["puzzles"]["reference_sha256"] = digest(args.reference)
        if args.opponent:
            games = half_arena.play((player, opponent), starts, args.cap)
            report["match"] = half_arena.summarize(games)
            report["match"].update(cap=args.cap, openings_sha256=digest(args.openings))

        args.out.mkdir(parents=True)
        if args.opponent:
            pgn = args.out / "games.pgn"
            names = ("candidate-" + candidate["inference"], "opponent-" + report["opponent"]["inference"])
            half_arena.write_pgn(pgn, games, names)
            report["match"]["pgn_sha256"] = digest(pgn)
        save_json(args.out / "report.json", report)
        print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
