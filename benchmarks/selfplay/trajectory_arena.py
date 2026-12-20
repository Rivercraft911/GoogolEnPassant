"""Play color-swapped matches between two batch policies with python-chess."""
from collections import Counter

import chess
import numpy as np


def _starts(openings):
    if not isinstance(openings, list) or not openings:
        raise ValueError("Expected a nonempty list of opening histories")
    starts, seen = [], set()
    for i, line in enumerate(openings):
        if not isinstance(line, list) or not all(isinstance(m, str) for m in line):
            raise ValueError(f"Expected UCI strings for opening {i}")
        board = chess.Board()
        for uci in line:
            move = board.push_uci(uci)
            if not move or move.uci() != uci or board.outcome(claim_draw=True):
                raise ValueError(f"Invalid or terminal opening {i} at {uci}")
        if tuple(line) in seen:
            raise ValueError(f"Duplicate opening history {i}")
        seen.add(tuple(line))
        starts.append(board)
    return starts


def play(players, openings, *, cap=320, incremental=False):
    """Play up to cap plies after each opening. The first player is the candidate.

    Each player receives copies with the complete move history and returns
    one legal chess.Move per board. Return pairs in book order, White first.
    """
    if type(cap) is not int or cap < 1:
        raise ValueError("Expected a positive integer ply cap")
    if len(players) != 2 or not all(callable(p) for p in players):
        raise ValueError("Expected two batch policies")
    starts = _starts(openings)
    live = {(i, white): b.copy() for i, b in enumerate(starts) for white in (True, False)}
    if incremental:
        from benchmarks.selfplay.v64_fast import Claims
        claims = {k: Claims(b) for k, b in live.items()}
    games = {}
    for ply in range(1, cap + 1):
        batches = [[], []]
        for key, board in live.items():
            batches[int(board.turn != key[1])].append(key)
        for player, keys in zip(players, batches, strict=True):
            if not keys:
                continue
            moves = player([live[key].copy() for key in keys])
            if not isinstance(moves, list) or len(moves) != len(keys):
                raise ValueError("Expected a list with one move per board")
            for key, move in zip(keys, moves, strict=True):
                i, white = key
                board = live[key]
                if not isinstance(move, chess.Move) or not board.is_legal(move):
                    raise ValueError(f"Illegal move {move} at opening {i}, ply {ply}")
                if incremental:
                    end = claims[key].push(move)
                else:
                    board.push(move)
                    end = board.outcome(claim_draw=True)
                if end or ply == cap:
                    games[key] = dict(opening=i, opening_plies=len(starts[i].move_stack),
                                      candidate_white=white, line=[m.uci() for m in board.move_stack],
                                      result=end.result() if end else "*",
                                      reason=end.termination.name if end else "PLY_LIMIT")
                    del live[key]
        if not live:
            break
    return [games[i, white] for i in range(len(starts)) for white in (True, False)]


def summarize(games):
    """Score complete matches and bootstrap whole openings for at least 32 pairs.

    With unfinished games, report the possible score range only. As in
    half_arena, the bootstrap is conditional on the two players.
    """
    n = len(games) // 2
    if not n or len(games) != 2 * n:
        raise ValueError("Expected two games per opening")
    points = np.empty((n, 2))
    seen, prefixes, reasons = set(), {}, Counter()
    for game in games:
        i, white = game["opening"], game["candidate_white"]
        if (type(i) is not int or not 0 <= i < n or type(white) is not bool
                or (i, white) in seen):
            raise ValueError("Expected both colors once per opening")
        seen.add((i, white))
        size, line = game["opening_plies"], game["line"]
        if type(size) is not int or not 0 <= size < len(line):
            raise ValueError("Invalid opening length")
        prefix = line[:size]
        if prefixes.setdefault(i, prefix) != prefix:
            raise ValueError(f"Different histories for opening {i}")
        result, reason = game["result"], game["reason"]
        scores = {"1-0": white, "0-1": not white, "1/2-1/2": .5, "*": np.nan}
        if result not in scores or (result == "*") != (reason == "PLY_LIMIT"):
            raise ValueError("Invalid result or inconsistent ply limit")
        reasons[reason] += 1
        points[i, int(white)] = scores[result]

    incomplete = int(np.isnan(points).sum())
    low = float(np.nansum(points) / len(games))
    seed, reps, interval = 9396148, 20_000, None
    if not incomplete and n >= 32:
        draws = np.random.default_rng(seed).integers(n, size=(reps, n))
        samples = points.mean(axis=1)[draws].mean(axis=1)
        interval = np.quantile(samples, [.025, .975]).tolist()
    return dict(opening_pairs=n, complete_pairs=int(np.isfinite(points).all(axis=1).sum()),
                games=len(games), wins=int((points == 1).sum()), draws=int((points == .5).sum()),
                losses=int((points == 0).sum()), incomplete=incomplete, reasons=dict(reasons),
                score=None if incomplete else low, observed_score_bounds=[low, low + incomplete / len(games)],
                paired_bootstrap_95pct=interval, bootstrap_seed=seed, bootstrap_replicates=reps)
