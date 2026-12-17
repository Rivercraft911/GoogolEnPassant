"""Play both colors from the first N histories in a historical opening book.

Supply a JSON list of objects with a "uci" list of moves from the initial board.
Optional "fen" and zero-based "index" fields are checked. Follow the v3 quiet
opening protocol for draw claims, unfinished games and paired uncertainty.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import chess
import chess.pgn
import numpy as np

from gep.board import legal_moves, predict
from gep.play import load_player
from gep.training.core import digest


def read_openings(path, pairs):
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not 1 <= pairs <= len(rows):
        raise ValueError("Expected enough opening histories for all pairs")
    starts, seen = [], set()
    for i, row in enumerate(rows[:pairs]):
        board = chess.Board()
        if row.get("index", i) != i or not isinstance(row["uci"], list):
            raise ValueError(f"Invalid opening record {i}")
        for uci in row["uci"]:
            if board.outcome(claim_draw=True) or not board.push_uci(uci):
                raise ValueError(f"Invalid history at opening {i}")
        if board.outcome(claim_draw=True) or row.get("fen", board.fen()) != board.fen():
            raise ValueError(f"Terminal or inconsistent opening {i}")
        key = tuple(board.fen().split()[:4])
        if key in seen:
            raise ValueError(f"Duplicate opening endpoint {i}")
        seen.add(key)
        starts.append(board)
    return starts


def choices(model, boards):
    scores, flips = predict(model, boards)
    for board, policy, flip in zip(boards, scores, flips, strict=True):
        # max keeps python-chess order on ties. The shared encoder drops underpromotions.
        yield max(legal_moves(board, flip), key=lambda item: policy[item[0]])[1]


def play(models, starts, cap):
    """Keep the complete opening history with the referee. Models see current boards."""
    live = {(i, white): b.copy() for i, b in enumerate(starts) for white in (True, False)}
    games = {}
    for ply in range(1, cap + 1):
        groups = [[], []]
        for key, board in live.items():
            groups[int(board.turn != key[1])].append((key, board))
        for model, group in zip(models, groups, strict=True):
            if not group:
                continue
            moves = choices(model, [b for _, b in group])
            for (key, board), move in zip(group, moves, strict=True):
                board.push(move)
                outcome = board.outcome(claim_draw=True)
                if outcome or ply == cap:
                    result = outcome.result() if outcome else "*"
                    reason = outcome.termination.name if outcome else "PLY_LIMIT"
                    games[key] = (live.pop(key), result, reason)
        if not live:
            break
    return games


def summarize(games):
    """Score from the candidate's perspective. Bound each capped game by 0 and 1."""
    n = len(games) // 2
    if not n or set(games) != {(i, c) for i in range(n) for c in (True, False)}:
        raise ValueError("Expected two games for every opening")
    points = np.empty((n, 2))
    reasons = Counter()
    for (i, white), (_, result, reason) in games.items():
        points[i, int(white)] = {"1-0": white, "0-1": not white, "1/2-1/2": .5, "*": np.nan}[result]
        reasons[reason] += 1

    low = np.nan_to_num(points, nan=0.).mean(axis=1)
    high = np.nan_to_num(points, nan=1.).mean(axis=1)
    complete = low[low == high]
    seed, samples = 9396148, 20_000
    interval = None
    if n >= 32:
        idx = np.random.default_rng(seed).integers(n, size=(samples, n))
        interval = [float(np.quantile(low[idx].mean(1), .025)),
                    float(np.quantile(high[idx].mean(1), .975))]
    return dict(opening_pairs=n, complete_pairs=len(complete), games=len(games),
                wins=int((points == 1).sum()), draws=int((points == .5).sum()),
                losses=int((points == 0).sum()), truncated=int(np.isnan(points).sum()),
                pairs_won=int((complete > .5).sum()), pairs_tied=int((complete == .5).sum()),
                pairs_lost=int((complete < .5).sum()), reasons=dict(reasons),
                score=float(low.mean()) if len(complete) == n else None,
                observed_score_bounds=[float(low.mean()), float(high.mean())],
                paired_bootstrap_95pct=interval, bootstrap_seed=seed, bootstrap_replicates=samples,
                uncertainty="Approximate interval from resampling whole openings. Bounds include "
                            "all possible cap results. Historical openings may overlap training. "
                            "This excludes variation across training seeds.")


def write_pgn(path, games, names):
    with path.open("x", encoding="utf-8") as stream:
        for (i, white), (board, result, reason) in sorted(games.items()):
            first, second = names if white else names[::-1]
            game = chess.pgn.Game.from_board(board)
            game.headers.update(Event="Paired opening diagnostic", Round=str(i + 1),
                                White=first, Black=second, Result=result, EndReason=reason)
            print(game, end="\n\n", file=stream)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "openings", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--opponent-weights", "--pawn", type=Path, required=True)
    players = ("compact-reply", "echo", "echo-single", "workspace", "echo-workspace", "echo-recall")
    parser.add_argument("--candidate-arch", choices=players, default="compact-reply")
    parser.add_argument("--opponent", choices=("pawn", "pawn-full") + players, default="pawn")
    parser.add_argument("--pairs", type=int, default=64)
    parser.add_argument("--cap", type=int, default=240, help="model plies after the opening")
    parser.add_argument("--pgn", type=Path)
    args = parser.parse_args(argv)
    if args.candidate_arch == args.opponent:
        parser.error("Choose distinct architectures so both checkpoint hashes are recorded")
    if not 1 <= args.cap <= 256:
        parser.error("Expected a cap of 1 to 256 plies")
    outputs = [args.out] + ([args.pgn] if args.pgn else [])
    if len({p.resolve() for p in outputs}) != len(outputs) or any(p.exists() for p in outputs):
        parser.error("Use separate new output files")
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
    names = (args.candidate_arch, args.opponent)
    paths = (args.candidate, args.opponent_weights)
    hashes = {name: digest(path) for name, path in zip(names, paths)}
    hashes["openings"] = digest(args.openings)
    starts = read_openings(args.openings, args.pairs)
    models = [load_player(path, arch=name) for name, path in zip(names, paths)]
    games = play(models, starts, args.cap)
    summary = summarize(games)
    if args.pgn:
        write_pgn(args.pgn, games, names)
        hashes["pgn"] = digest(args.pgn)
    summary.update(candidate=names[0], opponent=names[1], cap=args.cap, sha256=hashes,
                   opening_selection="First N histories in file order, both colors",
                   rules="First legal maximum, queen promotions, immediate draw claims, no search")
    text = json.dumps(summary, allow_nan=False, indent=2)
    with args.out.open("x", encoding="utf-8") as stream:
        print(text, file=stream)
    print(text)


if __name__ == "__main__":
    main()
