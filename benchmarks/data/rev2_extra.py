"""Freeze additional development starts using a fixed policy and two offline searches.

Run from the checkout with python -B -m benchmarks.data.rev2_extra --work ../work.
Use only book.json as the input to rev2_matches. The scores never reach a player.
"""

import argparse
from collections import Counter
from pathlib import Path

import chess
import chess.engine
import numpy as np

from benchmarks.data.rev2_bundle import DEVELOPMENT
from benchmarks.data.rev2_cache import PROTECTED, blocked, check
from benchmarks.data.rev2_openings import TEMPERATURE, advance, placement, previous, views
from benchmarks.data.rev2_sprint import MANIFEST, SUITES, keys
from benchmarks.data.rev2_suites import NODES, STOCKFISH, evaluate
from benchmarks.data.rev2_teacher_panel import RELEASE, digest_keys
from benchmarks.evaluation.rev2_matches import book, digest, read, save
from benchmarks.evaluation.rev2_teacher import PANEL
from gep.board import legal_moves, predict


SEED = 633209
PLIES, BATCH, POOL = 14, 128, 1792
COUNT, LIMIT = 320, 100
FORECAST = {
    "dev": "b6a6bbb089081d6af0a12067436e2488d63b4c38f1507b8f2c4210046ee8b1ae",
    "train": "6e6bcd6eae91e45ff27ead280a06b98e1c258774a6eb26da1e2f1d7265ee5071",
}


def forecast_keys(game):
    """Cover the whole source pool, including both proposals and all two-ply targets."""
    board = chess.Board()
    for i, move in enumerate(game["root"], 1):
        if not board.push_uci(move):
            raise ValueError("Null move in forecast history")
        if i in (4, 10, len(game["root"])):
            yield placement(board)
    for proposal in game["branches"]:
        for line in proposal:
            child = board.copy(stack=False)
            for move in line["moves"][:2]:
                if not child.push_uci(move):
                    raise ValueError("Null move in forecast branch")
                yield placement(child)


def exclusions(work, guard):
    deny = blocked(work)
    prefixes, roots, previous_paths = previous(work)
    deny.update(prefixes | roots)
    prior = {p: digest(work / p) for p in previous_paths}
    for line in book(check(work / "v61/openings/dev.json", DEVELOPMENT)):
        deny.update(keys(line))

    # Every V63 line comes from this larger pool. Never open a reserved book.
    folder = work / "v61/suites"
    inputs = read(check(folder / "manifest.json", SUITES))["inputs"]
    for path, stamp, field in ((folder / "inputs.json", inputs, "lines"),
                               (work / "v63/panel/panel.json", PANEL, "rows")):
        for row in read(check(path, stamp))[field]:
            guard()
            deny.update(keys(row["line"]))
    for split, stamp in FORECAST.items():
        folder = work / f"v61/data/pair{split}"
        meta = read(check(folder / "manifest.json", stamp))
        for game in read(check(folder / "games.json", meta["games_sha256"])):
            guard()
            deny.update(forecast_keys(game))
    return deny, dict(masks=PROTECTED, previous=prior, development=DEVELOPMENT, suite_pool=inputs,
                      teacher_panel=PANEL, forecast=FORECAST, excluded_sha256=digest_keys(deny))


def fresh(line, deny):
    """Check for cycles, even when a different side moves or rights have changed."""
    if len(line) != PLIES:
        raise ValueError("Wrong opening length")
    board = chess.Board()
    seen = {placement(board)}
    family = set()
    for i, move in enumerate(line, 1):
        if not board.push_uci(move):
            raise ValueError("Null move in opening")
        key = placement(board)
        if key in seen:
            return None
        seen.add(key)
        if i in (4, 10, PLIES):
            family.add(key)
    if board.outcome(claim_draw=True) or board.legal_moves.count() < 2 or family & deny:
        return None
    return family


def first_four(model, rng, cache):
    """Reuse logits for identical histories, drawing fresh Gumbel noise each time."""
    lines = [()] * BATCH
    for _ in range(4):
        missing = [line for line in dict.fromkeys(lines) if line not in cache]
        if missing:
            boards = [chess.Board() for _ in missing]
            for line, board in zip(missing, boards, strict=True):
                for move in line:
                    board.push(move)
            logits, flips = predict(model, boards)
            for line, b, scores, flip in zip(missing, boards, logits, flips, strict=True):
                ids, moves = zip(*legal_moves(b, flip))
                cache[line] = (scores[list(ids)], moves)
        for i, line in enumerate(lines):
            scores, moves = cache[line]
            choice = (scores + TEMPERATURE * rng.gumbel(size=len(scores))).argmax()
            lines[i] = (*line, moves[choice])
    return lines


def sample(model, deny, guard):
    rng = np.random.default_rng(SEED)
    used, lines, stats = set(deny), [], Counter()
    cache, drawn, pending = {}, set(), {}
    for _ in range(2048):
        guard()
        stats["drawn"] += BATCH
        # In standard chess the earliest possible mate is on ply four.
        for moves in first_four(model, rng, cache):
            if moves in drawn:
                stats["removed_prefix"] += 1
                continue
            drawn.add(moves)
            b = chess.Board()
            for move in moves:
                b.push(move)
            prefix = placement(b)
            if prefix in used or prefix in pending:
                stats["removed_prefix"] += 1
            elif b.outcome(claim_draw=True):
                stats["terminal_early"] += 1
            else:
                pending[prefix] = b
        if len(pending) < BATCH:
            continue
        group = advance(list(pending.values()), PLIES - 4, rng, model)
        stats["terminal_late"] += len(pending) - len(group)
        pending.clear()
        for b in group:
            line = [m.uci() for m in b.move_stack]
            family = fresh(line, used)
            if family is None:
                stats["cycle_forced_or_overlap"] += 1
            else:
                used.update(family)
                lines.append(line)
        print("Drawn", stats["drawn"], "distinct", len(lines), flush=True)
        if len(lines) >= POOL:
            stats.update(pool=POOL, surplus=len(lines) - POOL)
            return lines[:POOL], stats
    raise ValueError("Too few independent opening families")


def training_hits(work, lines, guard):
    """Match all four views of the ten-ply branches and final starts."""
    lookup = {v: k for line in lines for k in keys(line)[1:] for v in views(k)}
    folder = work / "v61/data"
    shards = read(check(folder / "manifest20.json", MANIFEST))["shards"]
    hits = set()
    for item in shards:
        guard()
        with np.load(check(folder / item["file"], item["sha256"])) as data:
            hits.update(lookup.get(x.tobytes()) for x in data["x"])
    hits.discard(None)
    return hits


def accepted(scores):
    return len(scores) == len(NODES) and all(
        type(s["cp"]) is int and abs(s["cp"]) <= LIMIT for s in scores)


def distribution(scores):
    result = {}
    for i, budget in enumerate(NODES):
        finite = [abs(row[i]["cp"]) for row in scores if row[i]["cp"] is not None]
        q = [0, 25, 50, 75, 90, 95, 100]
        result[str(budget)] = dict(mates=len(scores) - len(finite),
                                   within_limit=sum(x <= LIMIT for x in finite),
                                   abs_cp_percentiles=dict(zip(map(str, q), np.percentile(finite, q).tolist())))
    return result


def grade(engine, lines, out, signature, guard):
    """Keep the first qualifying starts in draw order. Resume at complete blocks."""
    scores, chosen, blocks = [], [], {}
    with chess.engine.SimpleEngine.popen_uci(str(check(engine, STOCKFISH))) as player:
        player.configure({"Threads": 1, "Hash": 16, "SyzygyProbeLimit": 0})
        for start in range(0, len(lines), 16):
            guard()
            path = out / f"block-{start:04}.json"
            chunk = lines[start:start + 16]
            if not path.exists():
                values = []
                for line in chunk:
                    guard()
                    values.append(evaluate(player, line))
                save(path, dict(source=signature, start=start, scores=values))
            block = read(path)
            if (block["source"] != signature or block["start"] != start
                    or len(block["scores"]) != len(chunk)):
                raise ValueError("Incorrect scoring block")
            blocks[path.name] = digest(path)
            scores.extend(block["scores"])
            chosen.extend(start + i for i, row in enumerate(block["scores"]) if accepted(row))
            print("Graded", len(scores), "qualifying", len(chosen), flush=True)
            if len(chosen) >= COUNT:
                return chosen[:COUNT], scores, blocks
    raise ValueError("Too few qualifying starts")


def build(work, out, guard):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    from benchmarks.evaluation.family_eval import load_checkpoint

    guard()
    out.mkdir(parents=True, exist_ok=True)
    parent = work.parent / "releases/v1.0.0/blunder.safetensors"
    model, meta = load_checkpoint(check(parent, RELEASE), expected="echo")
    deny, inputs = exclusions(work, guard)
    print("Loaded exclusion masks", flush=True)
    lines, stats = sample(model, deny, guard)
    hits = training_hits(work, lines, guard)
    rows = [line for line in lines if not hits.intersection(keys(line)[1:])]
    stats.update(training_rejections=len(lines) - len(rows), available=len(rows))
    guard()
    spec = dict(role="development only", seed=SEED, player=meta, temperature=TEMPERATURE,
                plies=PLIES, batch=BATCH, device="cpu", mlx=mx.__version__, numpy=np.__version__,
                chess=chess.__version__, sampler=digest(Path(__file__)), inputs=inputs,
                training=MANIFEST, engine=STOCKFISH, threads=1, hash_mib=16, nodes=list(NODES),
                max_abs_cp=LIMIT, first_qualifying=COUNT, counts=stats, lines=rows)
    save(out / "inputs.json", spec)
    signature = digest(out / "inputs.json")
    engine = work / "v18/teacher/stockfish/stockfish-macos-universal"
    selected, scores, blocks = grade(engine, rows, out, signature, guard)
    guard()
    chosen = [rows[i] for i in selected]
    used = deny | hits
    for line in chosen:
        family = fresh(line, used)
        if not family:
            raise ValueError("Overlapping or invalid selection")
        used.update(family)
    path = out / "book.json"
    save(path, chosen)
    if book(path) != chosen:
        raise ValueError("Book changed on replay")
    result = dict(role=spec["role"], inputs=signature, blocks=blocks, sha256=digest(path),
                  count=len(chosen), families=len({keys(line)[0] for line in chosen}),
                  selected=selected, counts=dict(**stats, graded=len(scores),
                      qualified=sum(map(accepted, scores)), selected=len(chosen)),
                  graded=distribution(scores), accepted=distribution([scores[i] for i in selected]),
                  first_moves=dict(Counter(line[0] for line in chosen)))
    save(out / "manifest.json", result)
    print(result["sha256"], result["counts"], result["accepted"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--stop", type=Path, action="append", default=[])
    args = p.parse_args()
    folder = args.work / "v63/extra"
    stops = [*args.stop, folder / "STOP", args.work / "v61/STOP",
             *(args.work / f"v{v}/control/STOP" for v in (27, 61, 62, 63))]

    def check_stop():
        if any(p.exists() for p in stops):
            raise InterruptedError("Stop requested")

    build(args.work, folder, check_stop)
