"""Compare complete, search-free BT4 and L1-long solutions on the frozen guardrails."""
import argparse
from collections import Counter
from pathlib import Path

import chess
import chess.syzygy
import numpy as np

from benchmarks.data.rev2_bt4 import ENCODING, EXPORTS, NETWORK, Teacher
from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_guardrails as cases
from benchmarks.evaluation.rev2_matches import L1, digest, read, save
from benchmarks.reporting import rev2_replay as replay
from benchmarks.reporting.rev2_comparison import paired
from benchmarks.selfplay.rev2_pairs import inputs

BATCH = 32
BLOCK = 256
FP32, = [sha for sha, precision in EXPORTS.items() if precision == "f32"]


def choose(teacher, boards, guard):
    """Ask BT4 for policy only. Match the queen-only, history-free archive adapter."""
    for i in range(0, len(boards), BATCH):
        guard()
        data, rows = inputs(boards[i:i+BATCH])
        legal = data["legal"]
        p = teacher(data["x"], data["aux"], data["m"], legal)
        if (p.shape != legal.shape or p[~legal].any() or (p < 0).any()
                or not np.allclose(p.sum(1), 1, rtol=0, atol=2e-6)):
            raise ValueError("Invalid teacher policy")
        for actions, probabilities in zip(rows, p, strict=True):
            yield actions[int(probabilities.argmax())][1]


def evaluate(work, folder, stage, guard):
    import onnxruntime as ort
    folder.mkdir(parents=True, exist_ok=True)
    rows, mates = cases.load_sources(work)
    fens = read(check(work/"v61/endgame_starts.json", cases.STARTS_SHA256))
    if len(fens) != 2048 or len(rows) != 8192:
        raise ValueError("Different diagnostic set")
    settings = dict(teacher=NETWORK, export=FP32, encoding=ENCODING, onnxruntime=ort.__version__,
                    batch=BATCH, block=BLOCK, chess=chess.__version__, seed=cases.SEED,
                    starts=cases.STARTS_SHA256, sources=cases.SOURCES,
                    program=digest(Path(__file__)))
    if stage != "grade":
        save(folder/"request.json", settings)
    if read(folder/"request.json") != settings:
        raise ValueError("Different teacher setup")
    request = digest(folder/"request.json")
    net = None
    if stage != "grade":
        net = Teacher(work/"v63/bt4/bt4-f32.onnx")
        if net.sha != FP32:
            raise ValueError("Different BT4 precision")

    def player(boards):
        return choose(net, boards, guard)

    result = {}
    with chess.syzygy.open_tablebase(str(work/"v46/tables")) as table:
        for kind, data in (("endgames", fens), ("puzzles", rows)):
            if stage not in (kind, "all", "grade"):
                continue
            blocks, merged = [], {}
            for i in range(0, len(data), BLOCK):
                guard()
                path = folder/f"{kind}-{i:04d}.json"
                items = data[i:i+BLOCK]
                is_game = kind == "endgames"
                ids = items if is_game else [r["original"]["PuzzleId"] for r in items]
                if not path.exists():
                    if stage == "grade":
                        raise FileNotFoundError(path)
                    summary, report = (cases.endgames(player, items, table) if is_game
                                       else cases.tactics(player, items, mates))
                    save(path, dict(request=request, offset=i, summary=summary, cases=report))
                part = read(path)
                decisions = part["cases"]
                if (part["request"] != request or part["offset"] != i or set(ids) != decisions.keys()
                        or len(ids) != len(decisions) or merged.keys() & decisions.keys()):
                    raise ValueError("Changed or repeated teacher cases")
                if is_game:
                    _, _, stats = replay._games(items, decisions, table)
                else:
                    originals = {row["original"]["PuzzleId"]:row["original"] for row in items}
                    _, stats = replay._puzzles(originals, mates, decisions)
                if part["summary"] != stats:
                    raise ValueError("Teacher replay disagrees with saved scores")
                blocks.append(digest(path))
                merged.update(decisions)
                print(kind, len(merged), "of", len(data), flush=True)
            result[kind] = dict(blocks=blocks, cases=merged)
    return settings, result


def compare(a, b):
    if not a or a.keys() != b.keys() or not all(type(v) is bool for x in (a, b) for v in x.values()):
        raise ValueError("Expected aligned binary cases")
    keys = sorted(a)
    large, small = (np.array([[x[k] for k in keys]]) for x in [a, b])
    return dict(**paired(large, small), new=int((large & ~small).sum()), lost=int((small & ~large).sum()),
                both=int((large & small).sum()), neither=int((~large & ~small).sum()))


def grade(work, folder, settings, result, reference, reference_sha256):
    # The L1 report was produced by the usual diagnostic run. Bind its exact receipt.
    l1 = read(check(reference, reference_sha256))
    if l1["weights_sha256"] != L1:
        raise ValueError("Expected L1-long")
    small = replay.validate(work, l1)
    large = {}
    game_scores, ends = Counter(), Counter()
    for fen, row in result["endgames"]["cases"].items():
        metric = "wins" if row["wdl"] == 2 else "draws"
        large.setdefault(metric, {})[fen] = row["success"]
        game_scores[row["result"]] += 1
        ends[row["reason"].lower()] += 1
    if sum(game_scores.values()) != 2048 or game_scores["*"]:
        raise ValueError("Expected complete games")
    large["puzzles"] = {k:v["solved"] for k,v in result["puzzles"]["cases"].items()}
    report = {key:compare(large[key], small[key]) for key in small}
    check(reference, reference_sha256)
    save(folder/"report.json", dict(request=settings, l1=L1, reference=reference_sha256,
                                     blocks={k:v["blocks"] for k,v in result.items()},
                                     bt4_vs_l1=report, terminations=dict(ends)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--stage", choices=("all", "endgames", "puzzles", "grade"), required=True)
    p.add_argument("--reference-sha256", help="L1-long diagnostic panel file digest, required for grading")
    args = p.parse_args()
    work = args.work.resolve()
    root = work/"v63/confirmation/diagnostics"
    folder = root/"bt4"
    if args.stage == "grade" and not args.reference_sha256:
        p.error("Missing reference panel digest")

    def guard():
        if any(f.exists() for f in (work/"v63/control/STOP", root/"STOP", folder/"STOP")):
            raise InterruptedError("Stopped teacher diagnostics")

    guard()
    settings, result = evaluate(work, folder, args.stage, guard)
    if args.stage == "grade":
        grade(work, folder, settings, result, root/"cache/l1-panels.json", args.reference_sha256)


if __name__ == "__main__":
    main()
