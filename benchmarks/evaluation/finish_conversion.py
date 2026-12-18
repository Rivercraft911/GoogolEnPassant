"""Compare full post-training conversions from independent, pre-promotion starts."""
import argparse
from collections import Counter
from pathlib import Path

import chess
import chess.syzygy
import numpy as np

from benchmarks.data.finish_positions import key
from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.conversion import _wdl, evaluate
from benchmarks.evaluation.rev2_matches import load, read, save
from benchmarks.reporting.rev2_comparison import paired
from benchmarks.training.finish_replay import ARMS, RELEASES
from gep.training.core import digest


def audit(rows, starts, tb, training):
    """Replay games, counting exact outcomes and still-winning opportunities after queening."""
    if len(rows) != len(starts):
        raise ValueError("Wrong number of finished lines")
    counts = Counter()
    passed = {2: [], 0: []}
    for row, start in zip(rows, starts, strict=True):
        board = chess.Board(start["fen"])
        if row["fen"] != start["fen"] or row["wdl"] != start["wdl"]:
            raise ValueError("Changed start or WDL")
        side, promoted, overlaps = board.turn, False, False
        if _wdl(board, tb) != start["wdl"] or not board.pieces(chess.PAWN, side):
            raise ValueError("Expected independently graded pre-promotion root")
        for uci in row["line"]:
            move = board.parse_uci(uci)
            if not move or board.outcome(claim_draw=True):
                raise ValueError("Move after terminal position or null move")
            if board.turn == side:
                if move.promotion not in (None, chess.QUEEN):
                    raise ValueError("Neural player underpromotion")
                if promoted and start["wdl"] == 2 and _wdl(board, tb) == 2:
                    overlaps |= key(board) in training
                    stale = False
                    for alt in list(board.legal_moves):
                        board.push(alt)
                        stale |= board.is_stalemate()
                        board.pop()
                    counts["stalemate_opportunities"] += int(stale)
                    board.push(move)
                    counts["stalemates_chosen_on_winning_boards"] += int(board.is_stalemate())
                    board.pop()
                promoted |= move.promotion == chess.QUEEN
            board.push(move)
        outcome = board.outcome(claim_draw=True)
        actual = (outcome.result(), outcome.termination.name) if outcome else ("*", "PLY_LIMIT")
        if actual != (row["result"], row["reason"]):
            raise ValueError("Result disagrees with replay")
        ok = bool(outcome and (outcome.winner == side or (start["wdl"] == 0 and outcome.winner is None)))
        passed[start["wdl"]].append(ok)
        if start["wdl"] == 2:
            counts["won_starts_reaching_promotion"] += int(promoted)
            counts["won_after_promotion"] += int(promoted and ok)
            counts["won_starts_visiting_training_family_after_promotion"] += int(overlaps)
    return dict(counts), passed


def run(work, data, runs, out, size, seeds):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    spec = read(data / "manifest.json")
    starts = read(check(data / "starts.json", spec["starts"]))
    train = read(check(data / "train.json", spec["train"]))
    training = {key(chess.Board(row["fen"])) for row in train}
    if len(training) != len(train):
        raise ValueError("Repeated training root")
    keys = {key(chess.Board(row["fen"])) for row in starts}
    if len(keys) != len(starts) or keys & training:
        raise ValueError("Repeated or overlapping diagnostic root")
    out.mkdir(parents=True, exist_ok=True)
    name, stamp = RELEASES[size]
    parent = check(work.parent / f"releases/v1.0.0/{size}.safetensors", stamp)
    paths = {"parent": parent}
    for seed in seeds:
        controls = []
        for arm in ARMS:
            tag = f"{arm}-{seed}"
            path = runs / f"{size}-{tag}" / "model.safetensors"
            info = read(path.with_suffix(".json"))
            if (info["arm"] != arm or info["seed"] != seed or info["inference"] != name
                    or info["parent"]["weights_sha256"] != stamp or info["finish_sha256"] != spec["train"]):
                raise ValueError(f"Unmatched {tag} checkpoint")
            controls.append(tuple(info[k] for k in ("archive_sha256", "positions", "steps", "batch",
                                  "rate", "order_sha256", "device", "script_sha256", "kl_weight")))
            paths[tag] = path
        if len(set(controls)) != 1:
            raise ValueError("Different control schedules")
    tables = work / "v46/tables"
    for file, sha in spec["table_sha256"].items():
        check(tables / file, sha)
    evidence = {}
    with chess.syzygy.open_tablebase(str(tables)) as tb:
        for tag, path in paths.items():
            report = out / f"{tag}.json"
            protocol = dict(weights=digest(path), manifest=digest(data / "manifest.json"),
                            evaluator=digest(__file__), cap=240, defender_seed=630418)
            if not report.exists():
                player, _ = load(path)
                records = []
                summary = evaluate(player, [r["fen"] for r in starts], tb, cap=protocol["cap"],
                                   seed=protocol["defender_seed"], records=records)
                save(report, dict(protocol=protocol, summary=summary, games=records))
            cached = read(report)
            if cached["protocol"] != protocol:
                raise ValueError(f"Different diagnostic at {report}")
            exposure, scores = audit(cached["games"], starts, tb, training)
            if any(sum(scores[w]) != cached["summary"][field] for w, field in
                   ((2, "wins_converted"), (0, "draws_saved"))):
                raise ValueError("Replayed outcomes disagree with grader")
            evidence[tag] = scores
            print(tag, cached["summary"], exposure, flush=True)
            save(out / f"{tag}-exposure.json", exposure)
    for wdl, label in ((2, "wins"), (0, "draws")):
        finish = np.asarray([evidence[f"finish-{s}"][wdl] for s in seeds])
        results = {}
        for baseline in ("parent", "ordinary", "shuffled"):
            ref = [evidence["parent" if baseline == "parent" else f"{baseline}-{s}"][wdl] for s in seeds]
            results[baseline] = paired(finish, ref)
        save(out / f"{label}.json", results)
        print(label, results, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "data", "runs", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--size", choices=tuple(RELEASES), required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[6311, 6312])
    a = p.parse_args()
    if min(a.seeds) < 0 or len(set(a.seeds)) != len(a.seeds):
        p.error("Expected distinct nonnegative seeds")
    run(**vars(a))


if __name__ == "__main__":
    main()
