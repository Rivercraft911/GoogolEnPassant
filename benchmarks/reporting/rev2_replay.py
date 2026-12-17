"""Recount the frozen Rev 2 panels from recorded moves without loading a policy."""

from collections import Counter
import json
from pathlib import Path
import random
import re

import chess
import chess.syzygy

from benchmarks.evaluation.rev2_guardrails import SEED, SOURCES, STARTS_SHA256, digest, load_sources


def _check(actual, expected, label):
    # Distinguish JSON booleans from integer counts and scores.
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError(f"Inconsistent {label}")


def _panels(work):
    rows, mates = load_sources(work)
    starts = work / "v61/endgame_starts.json"
    if digest(starts) != STARTS_SHA256:
        raise ValueError("Changed endgame starts")
    fens = json.loads(starts.read_text())
    lines = {r["original"]["PuzzleId"]: r["original"] for r in rows}
    if len(lines) != 8192 or len(set(fens)) != 2048:
        raise ValueError("Invalid frozen case counts")
    return lines, mates, fens


def _push(board, uci):
    move = board.push_uci(uci)
    if not move or move.uci() != uci:
        raise ValueError(f"Invalid recorded move {uci}")


def _puzzles(lines, mates, cases):
    first = decisions = 0
    solved = {}
    for key, source in lines.items():
        board = chess.Board(source["FEN"])
        line = source["Moves"].split()
        moves = cases[key]["moves"]
        correct = []
        for i, uci in zip(range(0, len(line), 2), moves, strict=True):
            board.push_uci(line[i])
            _push(board, uci)
            alternative = (i + 2 == len(line) and uci in mates.get((key, i // 2 + 1), ())
                           and board.is_checkmate())
            correct.append(uci == line[i + 1] or alternative)
            board.pop()
            board.push_uci(line[i + 1])
        solved[key] = all(correct)
        first += correct[0]
        decisions += len(correct)
        _check(cases[key], dict(moves=moves, correct=correct, first=correct[0], solved=solved[key]), key)
    return solved, dict(total=len(lines), solved=sum(solved.values()), first=first, decisions=decisions)


def _reply(board, table):
    def rank(move):
        board.push(move)
        end = board.outcome(claim_draw=True)
        if end:
            value = int(end.winner is not None)
        else:
            wdl = table.probe_wdl(board)
            value = int(wdl == -2) - int(wdl == 2)
        board.pop()
        return value

    choices = list(board.legal_moves)
    random.Random(f"{SEED}|{board.fen()}").shuffle(choices)
    return max(choices, key=rank).uci()


def _games(fens, cases, table):
    wins, draws = {}, {}
    scores, endings = Counter(), Counter()
    for index, fen in enumerate(fens):
        board = chess.Board(fen)
        color = board.turn
        kind = chess.syzygy.normalize_tablename(chess.syzygy.calc_key(board))
        wdl = table.probe_wdl(board)
        line = cases[fen]["line"]
        if wdl not in (0, 2) or not 1 <= len(line) <= 1000:
            raise ValueError(f"Invalid game from {fen}")
        repeated = False
        end = None
        for ply, uci in enumerate(line):
            if end:
                raise ValueError(f"Play after termination from {fen}")
            # Sample eight games per frozen stratum, independently of report order.
            if index % 64 == 0 and ply % 2 and uci != _reply(board, table):
                raise ValueError(f"Wrong seeded reply from {fen}")
            _push(board, uci)
            # Even a claim by intended move requires a previous second occurrence.
            repeated = repeated or board.is_repetition(2)
            end = board.outcome(claim_draw=repeated or board.halfmove_clock >= 99)
        if not end:
            raise ValueError(f"Unfinished game from {fen}")
        score = .5 if end.winner is None else int(end.winner == color)
        success = score == 1 if wdl == 2 else score >= .5
        group = wins if wdl == 2 else draws
        group[fen] = success
        scores[score] += 1
        endings[end.termination.name.lower()] += 1
        _check(cases[fen], dict(line=line, kind=kind, wdl=wdl, reason=end.termination.name,
                                result=end.result(), score=score, success=success), fen)
    summary = dict(games=len(fens), cap=1000, seed=SEED, start_wins=len(wins), start_draws=len(draws),
                   wins_converted=sum(wins.values()), draws_saved=sum(draws.values()),
                   wins=scores[1], draws=scores[.5], losses=scores[0], incomplete=0, terminations=endings)
    return wins, draws, summary


def validate(work: Path, report: dict):
    """Return aligned success flags. The caller binds the weights digest to its checkpoint."""
    stamps = {k: v for k, v in report.items() if k not in ("puzzles", "endgames", "summary")}
    weights = report.get("weights_sha256")
    if not isinstance(weights, str) or not re.fullmatch("[0-9a-f]{64}", weights):
        raise ValueError("Invalid checkpoint digest")
    _check(stamps, dict(weights_sha256=weights, seed=SEED, device="cpu", sources=SOURCES,
                        starts_sha256=STARTS_SHA256), "report stamps")
    lines, mates, fens = _panels(work)
    if report["puzzles"].keys() != lines.keys() or report["endgames"].keys() != set(fens):
        raise ValueError("Wrong panel IDs")
    flags, tactical = _puzzles(lines, mates, report["puzzles"])
    with chess.syzygy.open_tablebase(str(work / "v46/tables")) as table:
        wins, draws, games = _games(fens, report["endgames"], table)
    _check(report["summary"], dict(puzzles=tactical, endgames=games), "summary")
    return dict(puzzles=flags, wins=wins, draws=draws)
