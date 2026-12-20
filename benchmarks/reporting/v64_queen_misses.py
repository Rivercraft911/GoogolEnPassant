"""Post-hoc audit of the first lost tablebase win in saved queen transfer games."""
import argparse
from collections import Counter
from pathlib import Path

import chess
import chess.syzygy

from benchmarks.data.rev2_cache import check
from benchmarks.data.v64_queen import PARENTS, guard
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.evaluation.v64_queen import BLOCK, completed
from benchmarks.training.v64_queen import tag


def first_loss(row, game, tb):
    """Classify the first failure in a won start, including prospective claims."""
    if game["fen"] != row["fen"] or row["wdl"] != 2 or game["wdl"] != 2:
        raise ValueError("Expected the same winning start")
    board = chess.Board(row["fen"])
    player, promoted = board.turn, False
    for move in game["line"]:
        played = board.push_uci(move)
        if not played:
            raise ValueError("Unexpected null move")
        promoted |= bool(played.promotion)
        end = board.outcome(claim_draw=True)
        if end:
            if end.winner == player:
                return "converted"
            reason = end.termination.name.lower()
        elif tb.probe_wdl(board) == (2 if board.turn == player else -2):
            continue
        else:
            reason = "live"
        stage = "after" if promoted else "before"
        material = "bishop" if board.bishops else "no_bishop"
        return f"{stage}_{material}_{reason}"
    raise ValueError("Unfinished game without a recorded loss of the win")


def audit(work):
    guard(work)
    root = work / "v64/queen"
    final = completed(root)
    data = root / "data"
    starts = read(check(data / "pawns.json", read(data / "manifest.json")["files"]["pawns.json"]))
    result = {}
    with chess.syzygy.open_tablebase(str(work / "v46/tables")) as tb:
        for seed in PARENTS:
            runs = {}
            for stage, arm in ((0, "parent"), (final, "finish")):
                folder = root / "transfer" / tag(seed, stage, arm)
                recorded = read(folder / "results.json")
                games = []
                for i in range(0, len(starts), BLOCK):
                    games.extend(read(folder / f"games-{i}.json"))
                history = []
                for row, game, success in zip(starts, games, recorded["outcomes"], strict=True):
                    guard(work)
                    if row["wdl"] == 2:
                        status = first_loss(row, game, tb)
                        if success != (status == "converted"):
                            raise ValueError("First failure does not reproduce the graded result")
                        history.append((row["bishop"], status))
                runs[arm] = history
            result[str(seed)] = {}
            for bishop, label in ((False, "KPvK"), (True, "KBPvK")):
                outcomes = [[r for b, r in runs[arm] if b == bishop] for arm in ("parent", "finish")]
                before, after = outcomes
                lost, recovered = Counter(), Counter()
                for a, b in zip(before, after, strict=True):
                    if a == "converted" and b != a:
                        lost[b] += 1
                    if b == "converted" and a != b:
                        recovered[a] += 1
                result[str(seed)][label] = dict(parent=Counter(before), finish=Counter(after),
                                                newly_lost=lost, recovered_from=recovered)
    return dict(script=digest(Path(__file__)), starts=digest(data / "pawns.json"),
                python_chess=chess.__version__, rounds=final, outcomes=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, audit(args.work))
