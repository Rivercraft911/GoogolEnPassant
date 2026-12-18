"""Grade a locked distance trial on held-out actions and entire pre-promotion games."""
import argparse
from pathlib import Path

import chess
import chess.syzygy
import mlx.core as mx
import numpy as np

from benchmarks.data.finish_positions import key
from benchmarks.data.queen_distance import state
from benchmarks.data.queen_trial import guard
from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.conversion import evaluate
from benchmarks.evaluation.family_eval import load_checkpoint
from benchmarks.evaluation.rev2_matches import _play, aggregate, load, read, save
from benchmarks.reporting.rev2_comparison import paired
from benchmarks.selfplay.half_arena import choices
from benchmarks.training.queen_trial import ARMS, RELEASES, SEEDS
from gep.training.core import digest


def choices_report(player, rows, index, distance):
    boards = [chess.Board(r["fen"]) for r in rows]
    result = []
    for b, r, move in zip(boards, rows, player(boards), strict=True):
        d = int(distance[state(b, index)])
        if d != r["distance"] or d <= 0:
            raise ValueError("Inconsistent root grade")
        b.push(move)
        child = int(distance[state(b, index)]) if b.queens else -1
        gap = None if child < 0 else 1+child-d
        if ((child >= 0) != (move.uci() in r["winning"]) or (gap == 0) != (move.uci() in r["optimal"])
                or (gap is not None and gap < 0)):
            raise ValueError("Inconsistent chosen move grade")
        result.append(dict(move=move.uci(), excess_plies=gap))
    return result


def verify(games, starts, training):
    scores, overlap = {}, 0
    for g, r in zip(games, starts, strict=True):
        b = chess.Board(r["fen"])
        side = b.turn
        if g["fen"] != r["fen"] or g["wdl"] != r["wdl"]:
            raise ValueError("Different starts")
        hit = False
        for uci in g["line"]:
            if not b.push_uci(uci):
                raise ValueError("Null move")
            if b.occupied.bit_count() == 3 and b.queens and b.turn == side:
                hit |= key(b) in training
        end = b.outcome(claim_draw=True)
        pair = (end.result(), end.termination.name) if end else ("*", "PLY_LIMIT")
        if pair != (g["result"], g["reason"]):
            raise ValueError("Incorrect termination")
        tag = ("bishop" if r["bishop"] else "pawn") + ("_wins" if r["wdl"] == 2 else "_draws")
        scores.setdefault(tag, []).append(bool(end and (end.winner == side or
                                           (r["wdl"] == 0 and end.winner is None))))
        overlap += hit
    return scores, overlap


def grade(work, root, size):
    mx.set_default_device(mx.cpu)
    stop = lambda: guard(work)
    stop()
    data = root / "data"
    spec = read(data / "manifest.json")
    inputs = {name: check(data / name, sha) for name, sha in spec["files"].items()}
    train, roots, actions = (read(inputs[k]) for k in ("train.json", "starts.json", "choices.json"))
    training = {key(chess.Board(r["fen"])) for r in train}
    if len({key(chess.Board(r["fen"])) for r in train+roots+actions}) != len(train+roots+actions):
        raise ValueError("Repeated training or evaluation family")
    with np.load(inputs["table.npz"], allow_pickle=False) as archive:
        index, distance = archive["index"], archive["distance"]
    name, stamp = RELEASES[size]
    paths = {"parent": check(work.parent / f"releases/v1.0.0/{size}.safetensors", stamp)}
    for seed in SEEDS:
        for arm in ARMS:
            tag = f"{arm}-{seed}"
            path = root / "runs" / f"{size}-{tag}" / "model.safetensors"
            meta = read(path.with_suffix(".json"))
            if (meta["train_sha256"] != spec["files"]["train.json"] or meta["parent"]["weights_sha256"] != stamp
                    or meta["arm"] != arm or meta["seed"] != seed or meta["steps"] != 128):
                raise ValueError("Wrong checkpoint for trial")
            paths[tag] = path
    out = root / f"grade-{size}"
    out.mkdir(parents=True, exist_ok=True)
    results, summary = {}, {}
    with chess.syzygy.open_tablebase(str(work / "v46/tables")) as tb:
        for tag, path in paths.items():
            stop()
            dest = out / (tag+".json")
            protocol = dict(evaluator=digest(__file__), manifest=digest(data / "manifest.json"),
                            weights=digest(path), defender=630420, cap=240)
            if not dest.exists():
                model, _ = load_checkpoint(path, expected=name)

                def player(boards):
                    picked = []
                    for i in range(0, len(boards), 32):
                        stop()
                        picked.extend(choices(model, boards[i:i+32]))
                    return picked

                moves = choices_report(player, actions, index, distance)
                records = []
                grade_ = evaluate(player, [r["fen"] for r in roots], tb, cap=240, seed=630420, records=records)
                save(dest, dict(protocol=protocol, outcomes=grade_, games=records, choices=moves))
            official = read(dest)
            if official["protocol"] != protocol:
                raise ValueError("Stale grade")
            scores, overlap = verify(official["games"], roots, training)
            gaps = [r["excess_plies"] for r in official["choices"]]
            summary[tag] = dict(**{k:sum(v) for k,v in scores.items()}, assigned_moves=len(gaps),
                                optimal=gaps.count(0), lost_wins=gaps.count(None),
                                mean_excess_if_winning=float(np.mean([v for v in gaps if v is not None])),
                                incomplete=official["outcomes"]["incomplete"], games_visiting_training=overlap)
            results[tag] = scores
            print(tag, summary[tag], flush=True)
    effects = {}
    for category in results["parent"]:
        treatment = [results[f"distance-{s}"][category] for s in SEEDS]
        effects[category] = {}
        for base in ("parent", "ordinary", "subset", "wdl"):
            ref = [results["parent" if base=="parent" else f"{base}-{s}"][category] for s in SEEDS]
            effects[category][base] = paired(treatment, ref)
    primary = effects["pawn_wins"]
    advance = all(primary[g]["change"] >= .04 and min(primary[g]["by_seed"]) > 0 for g in ("wdl", "ordinary"))
    advance &= effects["pawn_draws"]["ordinary"]["change"] >= 0
    save(out / "results.json", dict(summary=summary, effects=effects, advance=bool(advance)))
    return advance


def screen(work, root, size):
    """Play the three ordinary comparisons only if the preregistered gate passed."""
    mx.set_default_device(mx.cpu)
    grade_ = read(root / f"grade-{size}/results.json")
    primary = grade_["effects"]["pawn_wins"]
    advance = all(primary[g]["change"] >= .04 and min(primary[g]["by_seed"]) > 0
                  for g in ("wdl", "ordinary"))
    advance &= grade_["effects"]["pawn_draws"]["ordinary"]["change"] >= 0
    if bool(advance) != grade_["advance"]:
        raise ValueError("Gate result disagrees with locked rule")
    if not advance:
        print(size, "did not pass the ordinary-game gate", flush=True)
        return
    openings = check(work / "v63/openings/screen.json",
                     "b2ef64ad28677092159d67fbdbe24a27c8b00d7de321d8750916cb09ae2eacc3")
    for control in ("ordinary", "wdl", "parent"):
        folders = []
        for seed in SEEDS:
            guard(work)
            player = root / "runs" / f"{size}-distance-{seed}/model.safetensors"
            rival = (work.parent / f"releases/v1.0.0/{size}.safetensors" if control == "parent"
                     else root / "runs" / f"{size}-{control}-{seed}/model.safetensors")
            moves, meta = load(rival)

            def guarded(boards):
                guard(work)
                return moves(boards)

            dest = root / "screen" / f"{size}-{control}-{seed}"
            _play(player, guarded, meta, openings, dest, 320,
                  "Greedy first maximum, queen promotions, immediate draw claims, no search")
            folders.append(dest)
        guard(work)
        summary = aggregate(folders, openings, root / "screen" / f"{size}-{control}", group_plies=4)
        print(size, control, summary["score"], summary["grouped"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--size", choices=tuple(RELEASES), required=True)
    p.add_argument("--screen", action="store_true", help="Run ordinary games for a qualifying size")
    args = p.parse_args()
    if args.screen:
        screen(args.work, args.root, args.size)
    else:
        print("Advance to ordinary games:", grade(args.work, args.root, args.size), flush=True)
