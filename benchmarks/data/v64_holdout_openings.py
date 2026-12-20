"""Build independent opening candidates without querying any student or its teacher."""

from collections import defaultdict
import csv
import hashlib
import random

import chess
import chess.engine

from benchmarks.data.rev2_bundle import BOOKS, DEVELOPMENT
from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_openings import placement, previous
from benchmarks.data.rev2_sprint import SUITES
from benchmarks.data.rev2_suites import LIMITS, NODES, PRIMARY, SOURCES, STOCKFISH, key_at, score_pool
from benchmarks.evaluation.rev2_matches import digest, read, save

SCALE = "ee67b8376b95027c3fa1f6abdd7311309d9fce4efefe1fc458feac7d4ad519f1"
SCALE_BOOK = "eefc83a5a3f94db30685b6cb8b28d960904576230f7221e998de208f6b7d8191"
V63 = "6d633eaa51492aa8c1e87b8d22e5e069bc3db7ed82421ab5a49f50f9db6f4de0"
EXTRA = "38e0b55583809c788ecfaa67a706326de42c97a08947b87ea79b2872aab62706"
PANEL = "734a0985119bd611d93206df64d47200c2bc2a0e64b0266f9c98301fc109411f"
PAIRDEV = "b6a6bbb089081d6af0a12067436e2488d63b4c38f1507b8f2c4210046ee8b1ae"
SEED = 640711
CONTINUATION_NODES = 2048
SUITE_NAMES = ("realistic", "balanced", "chaotic")
COUNT = 96
ENGINE = "v18/teacher/stockfish/stockfish-macos-universal"


def guard(work):
    if any((work / path / "STOP").exists() for path in ("v63/control", "v64", "v64/holdout")):
        raise InterruptedError("V64 holdout stopped")


def prior_keys(work):
    """Mask prior screens, their four-ply families, earlier branches and full starts.

    V61 reserve and transfer histories stay closed. Their starting positions are
    covered by the separate placement mask used in the comprehensive check.
    """
    primary = read(check(work / "v61/openings/manifest.json", PRIMARY))
    families, held, prior = previous(work)
    if primary["previous"] != {p: digest(work / p) for p in prior}:
        raise ValueError("Changed legacy opening families")

    def exclude(line, *, full=False):
        if len(line) < 4:
            raise ValueError("Missing opening family")
        board = chess.Board()
        for i, uci in enumerate(line, 1):
            if not board.push_uci(uci):
                raise ValueError("Null move in source")
            if i == 4:
                families.add(placement(board))
            if i in (10, len(line)) or (full and i >= 6):
                held.add(placement(board))

    for line in read(check(work / "v61/openings/dev.json", DEVELOPMENT)):
        exclude(line, full=True)
    for name, sha, key in (("v61/suites", SUITES, "suites"), ("v62/openings", BOOKS, "books"),
                           ("v63/openings", V63, "books"), ("v63/scale-openings", SCALE_BOOK, "suites")):
        path = work / name
        for group, rec in read(check(path / "manifest.json", sha))[key].items():
            for line in read(check(path / (group + ".json"), rec["sha256"])):
                exclude(line, full=True)
    meta = read(check(work / "v63/extra/manifest.json", EXTRA))
    for line in read(check(work / "v63/extra/inputs.json", meta["inputs"]))["lines"]:
        exclude(line)
    for record in read(check(work / "v63/panel/panel.json", PANEL))["rows"]:
        exclude(record["line"])
    root = work / "v61/data/pairdev"
    stamp = read(check(root / "manifest.json", PAIRDEV))["games_sha256"]
    for record in read(check(root / "games.json", stamp)):
        exclude(record["root"])
    return families, held


def prefixes(work):
    """Build distinct candidate families before generating or grading continuations."""
    rng = random.Random(SEED)
    families, held = prior_keys(work)
    source = work / "v61/sources/lichess"
    theory, third = defaultdict(list), {}
    for tsv, stamp in SOURCES.items():
        guard(work)
        with check(source / tsv, stamp).open(encoding="utf-8") as f:
            for item in csv.DictReader(f, delimiter="\t"):
                board, family = chess.Board(), None
                for token in item["pgn"].split():
                    if token.endswith("."):
                        continue
                    board.push_san(token)
                    if board.ply() == 3:
                        third.setdefault(placement(board), board.copy())
                    if board.ply() == 4:
                        family = placement(board)
                if family and family not in families and not board.outcome(claim_draw=True):
                    theory[family].append([m.uci() for m in board.move_stack])
    families.update(theory)
    # The named line can be short. Use the longest available complete prefix first.
    rows = []
    for lines in theory.values():
        lines.sort(key=len, reverse=True)
        for n in range(4):
            rows.append(dict(suite="realistic", prefix=lines[n % len(lines)]))
    expanded = []
    for board in third.values():
        for move in list(board.legal_moves):
            board.push(move)
            family = placement(board)
            if family not in families and not board.outcome(claim_draw=True):
                families.add(family)
                expanded.append([m.uci() for m in board.move_stack])
            board.pop()
    for line in rng.sample(expanded, 1280):
        rows.append(dict(suite="balanced", prefix=line))
    # Keep these separate even from *unselected* balanced prefixes.
    count = 0
    while count < 640:
        guard(work)
        board = chess.Board()
        for _ in range(8):
            if board.outcome(claim_draw=True):
                break
            board.push(rng.choice(list(board.legal_moves)))
        if board.ply() == 8 and not board.outcome(claim_draw=True):
            line = [m.uci() for m in board.move_stack]
            family = key_at(line, 4)
            if family not in families:
                families.add(family)
                rows.append(dict(suite="chaotic", prefix=line))
                count += 1
    return rows, held


def inventory(work, out):
    plans, held = prefixes(work)
    # A conservative family-only denial list for training producers. No UCI lines.
    keys = {key_at(row["prefix"], 4) for row in plans}
    save(out / "families.json", sorted(hashlib.sha256(x).hexdigest() for x in keys))
    save(out / "prefixes.json", plans)
    print("Opening candidate families", len(keys), digest(out / "families.json"), flush=True)
    return plans, held


def complete(player, spec, i):
    """Sample among near-best continuations. Grade separately with deeper searches."""
    board = chess.Board()
    for uci in spec["prefix"]:
        board.push_uci(uci)
    if spec["suite"] == "chaotic":
        return spec["prefix"]
    rng = random.Random(SEED + i)
    length = max(18, board.ply() + 8)
    while board.ply() < length:
        if board.outcome(claim_draw=True):
            return None
        pv = player.analyse(board, chess.engine.Limit(nodes=CONTINUATION_NODES),
                            multipv=3, game=object())
        scored = [(item["score"].pov(board.turn).score(mate_score=100000), item["pv"][0])
                  for item in pv if item.get("pv") and "score" in item]
        if not scored:
            raise ValueError("Continuation search returned no moves")
        best = max(s for s, _ in scored)
        board.push(rng.choice([m for s, m in scored if best - s <= 40]))
    return [m.uci() for m in board.move_stack]


def valid(line, held):
    if line is None:
        return False
    board = chess.Board()
    seen = {placement(board)}
    for i, move in enumerate(line, 1):
        if not board.push_uci(move):
            return False
        key = placement(board)
        if key in seen or (i >= 10 or i == len(line)) and key in held:
            return False
        seen.add(key)
    return (not board.outcome(claim_draw=True) and 2 <= board.legal_moves.count() <= 80
            and not any(m.promotion for m in board.legal_moves))


def qualifies(row):
    return (len(row["scores"]) == len(NODES)
            and all(type(s["cp"]) is int and abs(s["cp"]) <= LIMITS[row["suite"]]
                    for s in row["scores"]))


def generate(work, out):
    guard(work)
    plans, held = inventory(work, out)
    plan_sha = digest(out / "prefixes.json")
    folders = [out / d for d in ("continuations", "grades")]
    for folder in folders:
        folder.mkdir(exist_ok=True)
    engine = check(work / ENGINE, STOCKFISH)
    lines = []
    with chess.engine.SimpleEngine.popen_uci(str(engine)) as player:
        player.configure({"Threads": 1, "Hash": 16})
        for start in range(0, len(plans), 16):
            guard(work)
            path = folders[0] / f"{start:05d}.json"
            part = plans[start:start + 16]
            if not path.exists():
                result = [complete(player, row, start + i) for i, row in enumerate(part)]
                save(path, dict(plan=plan_sha, start=start, rows=result))
            record = read(path)
            if record["plan"] != plan_sha or record["start"] != start:
                raise ValueError("Cached continuations do not match requested prefixes")
            for i, (row, line) in enumerate(zip(part, record["rows"], strict=True)):
                if line is not None and line[:len(row["prefix"])] != row["prefix"]:
                    raise ValueError("Altered continuation")
                if valid(line, held):
                    lines.append(dict(suite=row["suite"], line=line, origin=start+i))
            if start % 128 == 0:
                print("Extended", start, "of", len(plans), flush=True)
    grades = score_pool(engine, lines, folders[1], lambda: guard(work))
    return [row for row in grades if qualifies(row)]
