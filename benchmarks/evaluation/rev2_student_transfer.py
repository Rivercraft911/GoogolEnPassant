"""Measure first-move transfer on the unsealed V63 teacher panel, CPU only.

    python -B -m benchmarks.evaluation.rev2_student_transfer --work ../work
    python -B -m benchmarks.evaluation.rev2_student_transfer --work ../work --arms l1_student --seeds 6341

Supply --millions 1 or --millions 1 3 to inspect published intermediate snapshots.
Each checkpoint is part of the same 5M schedule. Reuse only exact game/move grades.
"""
import argparse
import hashlib
import json
from pathlib import Path

import chess
import chess.engine
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_labels import bind
from benchmarks.data.rev2_sprint import MANIFEST
from benchmarks.evaluation import rev2_teacher as judge
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.evaluation.rev2_teacher_audit import GATE, validate
from benchmarks.reporting.rev2_comparison import check_match


ARMS = ("l1_student", "bt4")
SEEDS = (6341, 6342)
MILLIONS = (1, 3, 5)
DRAWS = 20_000


def checkpoint(root, arm, seed, million, shards, dev, labels, mlx):
    """Tie each snapshot to the corresponding published training cursor."""
    if (arm not in ARMS or seed not in SEEDS or million not in MILLIONS
            or bool(labels) != (arm == "bt4")):
        raise ValueError("Wrong teacher or training schedule")
    folder = root / "studies/from-scratch" / f"blunder-{arm}-{seed}"
    n = million * 2
    if million < 5:
        final = folder / "model.json"
        curve = read(final if final.exists() else folder / "progress.json")["curve"][:n]
        if len(curve) != n:
            raise ValueError("Snapshot not yet published")
        meta = check(folder / f"at-{million * 1_000_000}/model.json", curve[-1]["snapshot_sha256"])
        row = dict(read(meta), curve=curve)
        if (row["schedule_positions"], row["schedule_steps"]) != (5_000_000, 9770):
            raise ValueError("Different snapshot schedule")
    else:
        meta = folder / "model.json"
        row = read(meta)
    expected = dict(size="blunder", variant="echo", seed=seed, inference="rev2", passes=2,
                    params=469142, batch=512, warmup=256, blend=.8, precision="bf16", optimizer="muon",
                    dev_sha256=dev, shards=shards[:n], positions=million * 1_000_000, steps=n * 977,
                    mlx=mlx, snapshots=[1_000_000, 3_000_000], labels_sha256=labels.get("labels_sha256"),
                    teacher_export=labels.get("teacher_export"))
    if (any(row.get(k) != v for k, v in expected.items()) or row.get("order_seed", seed) != seed
            or row.get("teacher_adjustment", "raw") != "raw" or row.get("auxiliary", "none") != "none"
            or "arm" in row or len(row["curve"]) != n):
        raise ValueError("Unexpected student recipe")
    for index, item in enumerate(row["curve"]):
        order = np.random.default_rng([seed, index]).permutation(500_000).astype(np.int32)
        if (item["positions"] != (index + 1) * 500_000 or item["step"] != (index + 1) * 977
                or hashlib.sha256(order.tobytes()).hexdigest() != item["order"]):
            raise ValueError("Unexpected training cursor or shuffle")
    return check(meta.with_suffix(".safetensors"), row["weights_sha256"]), row


def replay(panel, records, guard):
    boards = []
    for case, row in zip(panel, records, strict=True):
        guard()
        board = chess.Board()
        for move in case["line"]:
            if not board.push_uci(move):
                raise ValueError("Null move in panel history")
        if (case["game"] != row["game"] or case["late"] != row["late"]
                or (board.occupied.bit_count() <= 12) != case["late"] or board.outcome(claim_draw=True)
                or set(row["grade"]) != set(row["moves"].values())):
            raise ValueError("Wrong position or teacher grades")
        for move in row["grade"]:
            if not board.parse_uci(move):
                raise ValueError("Null teacher move")
        boards.append(board)
    return boards


def picks(path, boards, guard):
    from benchmarks.selfplay.half_arena import choices
    from benchmarks.training.rev2 import load_model

    model = load_model(path)
    result = []
    for i in range(0, len(boards), judge.BLOCK):
        guard()
        result.extend(move.uci() for move in choices(model, boards[i:i + judge.BLOCK]))
    return result


def extra_score(folder, signature, engine, board, game, uci):
    """Never transfer scores between games, even if their final FENs agree."""
    if not board.parse_uci(uci):
        raise ValueError("Null student choice")
    path = folder / f"{game}-{uci}.json"
    key = dict(input=signature, game=game, move=uci, fen=board.fen())
    if not path.exists():
        grade = judge.evaluate(engine, board, uci)
        save(path, dict(**key, grade=grade, checksum=checksum(key, grade)))
    saved = read(path)
    grade = saved["grade"]
    if (any(saved.get(k) != v for k, v in key.items()) or saved["checksum"] != checksum(key, grade)
            or not 0 <= grade["points"] <= 1 or grade["nodes"] < 0):
        raise ValueError("Wrong cached child grade")
    return grade


def checksum(key, grade):
    return hashlib.sha256(json.dumps([key, grade], sort_keys=True, allow_nan=False).encode()).hexdigest()


def score(work, out, arms, seeds, millions, guard):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    from benchmarks.training.rev2 import select

    root = work / "v63"
    guard()
    panel, records = validate(root)
    spec = read(root / "gate/input.json")
    if (spec["evaluator"] != digest(Path(judge.__file__)) or spec["python_chess"] != chess.__version__
            or spec["mlx"] != mx.__version__):
        raise ValueError("Panel grading environment changed")
    engine = check(work / "v18/teacher/stockfish/stockfish-macos-universal", judge.STOCKFISH)
    boards = replay(panel, records, guard)
    shards, dev = select(check(work / "v61/data/manifest20.json", MANIFEST), 5_000_000)
    labels = bind(root / "labels/5m/bt4.json", shards)[0] if "bt4" in arms else {}
    cache = out / "grades"
    cache.mkdir(parents=True, exist_ok=True)
    save(out / "input.json", dict(gate=GATE, teacher=spec, training=MANIFEST, device="cpu"))
    signature = digest(out / "input.json")
    players = {}
    for million in millions:
        for seed in seeds:
            first = None
            for arm in arms:
                guard()
                path, row = checkpoint(root, arm, seed, million, shards, dev,
                                       labels if arm == "bt4" else {}, mx.__version__)
                if first:
                    check_match(first, row)
                first = row
                players[million, arm, seed] = path

    runs = {}
    with chess.engine.SimpleEngine.popen_uci(str(engine.resolve())) as player:
        player.configure(judge.OPTIONS)
        for key, path in players.items():
            million, arm, seed = key
            name = f"{arm}-{seed}-{million}m"
            selected = picks(path, boards, guard)
            for board, uci, row in zip(boards, selected, records, strict=True):
                guard()
                if uci not in row["grade"]:
                    row["grade"][uci] = extra_score(cache, signature, player, board, row["game"], uci)
            data = dict(input=signature, metadata=digest(path.with_suffix(".json")), weights=digest(path),
                        moves=selected, grades=[r["grade"][m] for r, m in zip(records, selected, strict=True)])
            dest = out / f"{name}.json"
            save(dest, data)
            runs[key] = (selected, digest(dest))
            print(name, "graded", len(selected), flush=True)
    return records, runs


def paired(delta, late, *, samples=DRAWS):
    """Average seeds within each source game. Preserve the two material counts."""
    if (delta.ndim != 2 or delta.shape[1:] != late.shape or late.dtype != bool
            or not late.any() or late.all() or not np.isfinite(delta).all()):
        raise ValueError("Expected paired seeds and two material groups")
    values = delta.mean(axis=0)
    rng = np.random.default_rng(judge.SEED)
    total = np.zeros(samples)
    result = {}

    def describe(x, means):
        return dict(games=len(x), change=float(x.mean()), ci95=np.quantile(means, [.025, .975]).tolist(),
                    better_games=int((x > 1e-12).sum()), worse_games=int((x < -1e-12).sum()))

    for name, mask in (("late", late), ("early", ~late)):
        group = values[mask]
        sums = np.empty(samples)
        for start in range(0, samples, 128):
            chunk = sums[start:start + 128]
            idx = rng.integers(len(group), size=(len(chunk), len(group)))
            chunk[:] = group[idx].sum(axis=1)
        total += sums
        result[name] = describe(group, sums / len(group))
    result["all"] = describe(values, total / len(values))
    result["by_seed"] = delta.mean(1).tolist()
    return result


def summarize(records, players, *, samples=DRAWS):
    """Each arm is a seed-by-game array of UCI choices in the same order."""
    n = len(records)
    if len({r["game"] for r in records}) != n or not players:
        raise ValueError("Missing students or repeated games")
    late = np.array([r["late"] for r in records])
    l1, bt4 = (np.array([r["moves"][k] for r in records]) for k in ("l1", "archive_input"))

    def points(moves):
        return np.array([r["grade"][m]["points"] for r, m in zip(records, moves, strict=True)])

    a, b = points(l1), points(bt4)
    masks = dict(all=np.ones(n, bool), early=~late, late=late, disagree=l1 != bt4,
                 bt4_better=b > a, bt4_worse=b < a, disagree_tied=(a == b) & (l1 != bt4))
    report = dict(games={name: int(m.sum()) for name, m in masks.items()}, students={})
    scores = {}
    for arm, moves in players.items():
        if moves.ndim != 2 or not moves.size or moves.shape[1] != n:
            raise ValueError("Expected one move per student and panel game")
        scores[arm] = values = np.stack([points(row) for row in moves])
        choices = {}
        for name, mask in masks.items():
            subset = moves[:, mask]
            choices[name] = dict(decisions=subset.size, l1=int((subset == l1[mask]).sum()),
                                 bt4=int((subset == bt4[mask]).sum()),
                                 neither=int(((subset != l1[mask]) & (subset != bt4[mask])).sum()),
                                 points=float(values[:, mask].mean()) if mask.any() else None)
        report["students"][arm] = dict(choices=choices,
            vs_l1_teacher=paired(values - a, late, samples=samples),
            vs_bt4_teacher=paired(values - b, late, samples=samples))
    if set(players) == set(ARMS):
        if scores["bt4"].shape != scores["l1_student"].shape:
            raise ValueError("Unmatched seeds")
        delta = scores["bt4"] - scores["l1_student"]
        report["bt4_minus_l1_student"] = paired(delta, late, samples=samples)
        report["by_teacher"] = {}
        for name, mask in masks.items():
            x, y = (players[k][:, mask] for k in ARMS)
            diff = delta[:, mask]
            report["by_teacher"][name] = dict(decisions=diff.size, different=int((x != y).sum()),
                switched_to_bt4=int(((x != bt4[mask]) & (y == bt4[mask])).sum()),
                switched_from_bt4=int(((x == bt4[mask]) & (y != bt4[mask])).sum()),
                better=int((diff > 0).sum()), worse=int((diff < 0).sum()),
                change=float(diff.mean()) if mask.any() else None)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--millions", nargs="+", type=int, choices=MILLIONS, default=MILLIONS)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = p.parse_args(argv)
    work = args.work.resolve()
    out = work / "v63/student-transfer"
    for items in (args.arms, args.seeds, args.millions):
        if len(items) != len(set(items)):
            p.error("Duplicate arm, seed or checkpoint")

    def guard():
        stops = [out / "STOP", work / "v61/STOP", work / "v63/studies/blunder-teacher/STOP",
                 *(work / f"v{v}/control/STOP" for v in (27, 61, 62, 63))]
        if any(path.exists() for path in stops):
            raise InterruptedError("Student transfer stopped")

    records, runs = score(work, out, args.arms, args.seeds, args.millions, guard)
    for million in args.millions:
        guard()
        players = {arm: np.array([runs[million, arm, seed][0] for seed in args.seeds])
                   for arm in args.arms}
        files = {f"{arm}-{seed}-{million}m.json": runs[million, arm, seed][1]
                 for arm in args.arms for seed in args.seeds}
        stats = summarize(records, players)
        report = dict(role="development move grades", input=digest(out / "input.json"), files=files,
                      script=digest(Path(__file__)), seeds=list(args.seeds), positions=million * 1_000_000,
                      draws=DRAWS, bootstrap_seed=judge.SEED, late_max_pieces=12, **stats)
        name = "-".join(["summary", *args.arms, *map(str, args.seeds), f"{million}m.json"])
        save(out / name, report)
        print(name, stats.get("bt4_minus_l1_student") or
              stats["students"][args.arms[0]]["vs_l1_teacher"], flush=True)


if __name__ == "__main__":
    main()
