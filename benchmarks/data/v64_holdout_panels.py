"""Generate new V64 tactical and conversion panels without any model scores."""

from collections import Counter
import csv
import io
import json
import random
import re
import subprocess

import chess
import chess.syzygy

from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_openings import placement
from benchmarks.data.v64_holdout_openings import SEED, guard
from benchmarks.evaluation.rev2_guardrails import SOURCES
from benchmarks.evaluation.rev2_matches import read

# The V45 selection only used the first 3 MiB of the second file. Drop its
# partial boundary row too. Never fetch or replace either byte range.
PREFIX = "93b90da55a043a4091ff663416757fb09e4533b838aa96ce7a37fc599f48ddba"
SUFFIX = "8433485163c725eabbb0c80f92cebb25070768d5cf61bf3af5f974abbfd57243"
V45 = "f865345741b949f77c82622708e5dd6f1b2cb4325a7ecf1cf731e08ab9600803"
PUBLIC = "099d54e681a07b9e82b4462aaf5436a6e833edc6f56b92ea7c2d2413f7efbe48"
V17 = "97469494254ff7209923b4ac3e17ddd27fc20502e8e1910df2f93307f53fd933"
TABLES = SOURCES["v46/checksums.json"]
PUZZLES = (1536, 1024, 1024, 512)  # Per solver color, low to high rating.
STRATA = {2: ("KQvKR", "KNPvK", "KRvKP", "KBvKP"), 0: ("KRvKR", "KRvKP", "KRvKN", "KRvKB")}
ENDINGS = 256  # Per material and result.


def game_id(row):
    match = re.fullmatch(r"https://lichess.org/(?:game/)?([A-Za-z0-9]{8})(?:/(?:black|white))?#[0-9]+",
                         row["GameUrl"])
    if not match:
        raise ValueError("Cannot identify source game")
    return match.group(1)


def puzzle_stratum(row):
    band = sum(int(row["Rating"]) >= k for k in (1700, 2000, 2300))
    return band, "white" if row["FEN"].split()[1] == "b" else "black"


def fresh_rows(work):
    guard(work)
    prior = read(check(work / "v45/results.json", V45))["source"]
    compressed = (check(work / "v17/rated/puzzles-12MiB.zst", PREFIX).read_bytes()
                  + check(work / "v45/suffix.zst.part", SUFFIX).read_bytes())
    data = subprocess.run(["zstd", "--single-thread", "-dc"], input=compressed, capture_output=True)
    if data.returncode != 1 or b"premature end" not in data.stderr.lower():
        raise ValueError("Expected the pinned partial Zstandard frame")
    text = data.stdout[:data.stdout.rfind(b"\n") + 1].decode("utf-8")
    with check(work / "data/puzzles.csv", PUBLIC).open() as f:
        previous = {r["PuzzleId"] for r in csv.DictReader(f)}
    known = set()
    for name, sha in (("v17/rated/rows.jsonl", V17), ("v45/quarantine.jsonl", SOURCES["v45/quarantine.jsonl"])):
        with check(work / name, sha).open() as f:
            for line in f:
                row = json.loads(line)
                if "original" in row:
                    row = row["original"]
                previous.add(row["PuzzleId"])
                known.add(game_id(row))
    pending = []
    first = prior["complete_rows"] + 2
    for i, row in enumerate(csv.DictReader(io.StringIO(text)), 1):
        if i % 4096 == 0:
            guard(work)
        if row["PuzzleId"] in previous:
            known.add(game_id(row))
        elif (i >= first and len(row["Moves"].split()) >= 4 and int(row["Popularity"]) >= 80
              and int(row["NbPlays"]) >= 50 and int(row["RatingDeviation"]) <= 100):
            pending.append((i, row))
    if i != 358372 or first != 313603:
        raise ValueError("Unexpected puzzle range")
    random.Random(SEED).shuffle(pending)
    return [(n, row) for n, row in pending if game_id(row) not in known]


def puzzle_path(row):
    """Include setup, every decision, the final leaf and all defender boards."""
    board = chess.Board(row["FEN"])
    moves = row["Moves"].split()
    if len(moves) < 4 or len(moves) % 2 or not board.is_valid():
        raise ValueError("Bad source puzzle")
    path = [board.copy(stack=False)]
    for i, uci in enumerate(moves):
        if not board.push_uci(uci):
            raise ValueError("Null move in puzzle")
        if i % 2 == 0 and not 2 <= board.legal_moves.count() <= 80:
            return None
        path.append(board.copy(stack=False))
    # Controller and archive represent promotions to queen only. Avoid any
    # unrepresented child on both sides of the reference path.
    if any(any(m.promotion for m in b.legal_moves) for b in path):
        return None
    return path


def puzzles(work):
    """Bound each pool separately to keep the full-neighborhood scan compact."""
    counts = Counter()
    rows = []
    for i, (source_row, original) in enumerate(fresh_rows(work)):
        if i % 256 == 0:
            guard(work)
        k = puzzle_stratum(original)
        if counts[k] >= 2 * PUZZLES[k[0]]:
            continue
        if puzzle_path(original) is None:
            continue
        counts[k] += 1
        rows.append(dict(row=source_row, original=original))
    print("Fresh puzzle candidates", dict(counts), flush=True)
    return rows


def verify_tables(work):
    tables = read(check(work / "v46/checksums.json", TABLES))
    path = work / "v46/tables"
    if len(tables) != 35:
        raise ValueError("Expected complete four-piece tablebases")
    for name, sha in tables.items():
        check(path / name, sha)
    return path


def draw_board(kind, rng):
    white, black = kind.split("v")
    board = chess.Board.empty()
    for symbol, square in zip(white + black.lower(), rng.sample(range(64), 4), strict=True):
        board.set_piece_at(square, chess.Piece.from_symbol(symbol))
    board.turn = rng.choice(chess.COLORS)
    return board.mirror() if rng.getrandbits(1) else board


def eligible(board, tb, tag):
    """Require a real choice. A losing alternative makes draw defense informative."""
    if (not board.is_valid() or board.halfmove_clock or board.ep_square is not None
            or board.castling_rights or board.is_game_over() or board.legal_moves.count() < 2):
        return False
    moves = list(board.legal_moves)
    if any(m.promotion or board.is_capture(m) for m in moves) or tb.probe_wdl(board) != tag:
        return False
    results = set()
    for move in moves:
        board.push(move)
        try:
            if board.is_checkmate():
                return False
            results.add(-tb.probe_wdl(board))
        finally:
            board.pop()
    return results <= {-2, 0, 2} and max(results) == tag and len(results) > 1


def endings(work, count=1536):
    rng = random.Random(SEED)
    seen = set()
    records = []
    with chess.syzygy.open_tablebase(str(verify_tables(work)), load_dtz=False) as tb:
        for tag, kinds in STRATA.items():
            for kind in kinds:
                ready = 0
                # The 180M and historical masks covered 1,427 of the first
                # 1,536 drawn KRvKP neighborhoods. Expand this source only.
                target = count * (4 if (tag, kind) == (0, "KRvKP") else 1)
                for i in range(500000):
                    if i % 512 == 0:
                        guard(work)
                    board = draw_board(kind, rng)
                    if not eligible(board, tb, tag):
                        continue
                    key = placement(board)
                    if key not in seen:
                        seen.add(key)
                        records.append(dict(fen=board.fen(), kind=kind, wdl=tag))
                        ready += 1
                    if ready == target:
                        break
                print("Endgame pool", kind, tag, ready, "of", i + 1, flush=True)
                if ready < ENDINGS:
                    raise ValueError(f"Insufficient eligible {kind} endings at WDL {tag}")
    return records
