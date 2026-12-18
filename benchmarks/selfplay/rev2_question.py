"""Prepare and replay the frozen Blunder versus L1-long disagreements.

Use benchmarks.training.rev2_question to run these stages after the freeze.
"""
from collections import Counter
from pathlib import Path
import tempfile

import chess
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_extra import exclusions, training_hits
from benchmarks.data.rev2_sprint import keys
from benchmarks.data.rev2_steps import push
from benchmarks.data.rev2_suites import key_at
from benchmarks.data.rev2_teacher_panel import RELEASE
from benchmarks.evaluation.rev2_matches import book, digest, read, save
from benchmarks.reporting.rev2_pairs import bootstrap
from benchmarks.selfplay import rev2_pairs as pairs


SOURCE = "a7c8fd78decd35a9ff9ce9d9a479e17d1eb58a365ebb423d3ad0f9af684b1c2a"
EXTRA = "d2bbdb6afa7edfa5bcfbcbedd9e2c6c9fa57d148b55861bb280361d7e214bfa0"
SELECT, DRAWS = 624011, (624012, 624013, 624014, 624015)
BLOCK, LIMIT = 128, 4096


def publish(path, **arrays):
    """A partial NPZ is never a completed input, even on interruption."""
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        np.savez(f, **arrays)
        f.flush()
        try:
            path.hardlink_to(f.name)
        except FileExistsError:
            check(path, digest(Path(f.name)))
    return digest(path)


def history(row, *, audit=False):
    board = chess.Board()
    for move in row["line"]:
        if audit:
            if push(board, move):
                raise ValueError("Source history ended before the decision")
        elif not board.push_uci(move):
            raise ValueError("Null move")
    return board


def reserve(work, guard):
    """Use only the reserved self-play histories and protection masks or public pools."""
    folder = work / "v61/data/challenge"
    meta = read(check(folder / "manifest.json", SOURCE))
    spec = read(check(folder / "input.json", meta["input"]))
    games = []
    for name, sha in meta["files"].items():
        guard()
        block = read(check(folder / name, sha))
        if block["input"] != meta["input"]:
            raise ValueError("Different self-play source")
        games.extend(block["cases"])
    if (spec["parent"]["weights_sha256"] != RELEASE or spec["seed"] != 624010
            or len(games) != 32768 or len({g["game"] for g in games}) != len(games)):
        raise ValueError("Expected one decision per reserved Blunder game")
    deny, info = exclusions(work, guard)
    for line in book(check(work / "v63/extra/book.json", EXTRA)):
        deny.update(keys(line))
    hits = training_hits(work, [g["line"] for g in games], guard)
    return games, deny, hits, dict(info, extra=EXTRA, training_hits=len(hits))


def choose(games, deny, hits, student, teacher, guard):
    """Score legal top moves in bounded batches. Retain no confidence or other labels."""
    groups, seen = [[], []], set()
    counts = Counter()
    for start in range(0, len(games), 64):
        guard()
        live, rows = [], []
        for game in games[start:start + 64]:
            board = history(game)
            family = {pairs.placement(board), key_at(game["line"], 10)}
            if seen & family or board.outcome(claim_draw=True):
                raise ValueError("Repeated branch or invalid history")
            seen.update(family)
            if family & deny or family & hits:
                counts["excluded"] += 1
                continue
            live.append(board)
            rows.append(game)
        if not rows:
            continue
        for game, board, a, b in zip(rows, live, student(live), teacher(live), strict=True):
            if a == b:
                counts["agreement"] += 1
                continue
            late = board.occupied.bit_count() <= 12
            slot = int(pairs.rng(SELECT, game["game"], 2).integers(2))
            moves = [a.uci(), b.uci()]
            groups[late].append(dict(**game, late=late, moves=moves[::-1] if slot else moves,
                                     student=slot))
    size = min(LIMIT, *map(len, groups))
    if not size:
        raise ValueError("Missing disagreement stratum")
    random = np.random.default_rng(SELECT)
    cases = [g[i] for g in groups for i in random.permutation(len(g))[:size]]
    random.shuffle(cases)
    return cases, dict(counts, disagreements=list(map(len, groups)), selected=len(cases))


def actor(path, expected, guard):
    import mlx.core as mx
    from benchmarks.evaluation.family_eval import load_checkpoint

    net, _ = load_checkpoint(path, expected)

    def predict(data):
        guard()
        logits, v, _ = net(*(mx.array(data[k]) for k in ("x", "aux", "m", "legal")))
        value = mx.sigmoid(v)
        mx.eval(logits, value)
        return np.asarray(logits), np.asarray(value)

    return predict


def simulate(players, cases, seed, deny):
    roots = [pairs.Root(g["game"], history(g), None, None) for g in cases]
    moves = [[r.board.parse_uci(u) for u in g["moves"]] for r, g in zip(roots, cases, strict=True)]
    scores, lines, rejected = pairs.continuations(players, roots, moves, seed, BLOCK, deny, actor="student")
    return [dict(game=g["game"], omitted=rejected[i]) if i in rejected
            else dict(game=g["game"], branches=lines[i], points=scores[i, ..., -1].tolist())
            for i, g in enumerate(cases)]


def replay(cases, records, deny):
    """Recover only terminal points, independently of the generator's value estimates."""
    outcomes, plies = [], 0
    for case, row in zip(cases, records, strict=True):
        if row["game"] != case["game"]:
            raise ValueError("Unmatched game")
        if "omitted" in row:
            if row["omitted"] not in ("excluded_branch", "branch_cap") or "branches" in row:
                raise ValueError("Unexpected omission")
            outcomes.append(row["omitted"])
            continue
        root = history(case)
        branches = row["branches"]
        if len(branches) != 2 or any(len(a) != 2 for a in branches):
            raise ValueError("Expected two proposals and two rivals")
        terminal = np.empty((2, 2))
        for a, r in np.ndindex(2, 2):
            line = branches[a][r]
            moves = line["moves"]
            if not 1 <= len(moves) <= pairs.CAP or moves[0] != case["moves"][a]:
                raise ValueError("Wrong forced move or length")
            board, end = root.copy(), None
            for move in moves:
                if end:
                    raise ValueError("Move after termination")
                end = push(board, move)
                if pairs.placement(board) in deny:
                    raise ValueError("Protected continuation")
            if not end or (end.result(), end.termination.name) != (line["result"], line["reason"]):
                raise ValueError("Wrong terminal result")
            terminal[a, r] = .5 if end.winner is None else float(end.winner == root.turn)
            plies += len(moves)
        if terminal.tolist() != row["points"]:
            raise ValueError("Recorded score differs from the original mover's points")
        outcomes.append(terminal.tolist())
    return dict(outcomes=outcomes, plies=plies)


def shards(out, signature, cases):
    for start in range(0, len(cases), BLOCK):
        for seed in DRAWS:
            job = dict(source=signature, start=start, seed=seed)
            yield out / f"draw-{start:05}-{seed}.json", job, cases[start:start + BLOCK]


def receipt(path, job):
    result = read(path.with_suffix(".verified"))
    record = read(path)
    expected = [g["omitted"] if "omitted" in g else g["points"] for g in record["games"]]
    if (result["job"] != job or record["job"] != job or result["draw"] != digest(path)
            or result["outcomes"] != expected):
        raise ValueError(f"Wrong draw or replay receipt for {path.name}")
    return result


def draw(path, job, cases, deny, players):
    """None means force a full audit, never generate a missing draw."""
    if players is not None and path.with_suffix(".verified").exists():
        receipt(path, job)
        return
    if players is not None and not path.exists():
        save(path, dict(job=job, games=simulate(players, cases, job["seed"], deny)))
    record = read(path)
    if record["job"] != job:
        raise ValueError("Wrong draw seed, source or offset")
    result = replay(cases, record["games"], deny)
    save(path.with_suffix(".verified"), dict(job=job, draw=digest(path), **result))
    print(path.name, result["plies"], "verified plies", flush=True)


def effects(terminal, student, late):
    """Choose on one rival, grade on the other, with half credit to each slot on ties."""
    means = terminal.mean(axis=1)
    gap = means[:, 1] - means[:, 0]
    pick = .5 + .5 * np.sign(gap)
    advantage = ((pick - (1 - student[:, None])) * gap[:, ::-1]).mean(axis=1)
    direct = (2 * student - 1) * gap.mean(axis=1)
    scores = np.column_stack([advantage, direct])
    return {k: dict(points=float(v.mean()), ci95=ci.tolist(), late=float(v[late].mean()),
                    other=float(v[~late].mean()))
            for k, v, ci in zip(("terminal_4_vs_l1", "student_vs_l1"), scores.T,
                               bootstrap(scores, late), strict=True)}


def collect(out, signature, cases, guard):
    terminal = np.full((len(cases), len(DRAWS), 2, 2), np.nan, dtype=np.float32)
    receipts, omitted, plies = {}, Counter(), 0
    for path, job, part in shards(out, signature, cases):
        guard()
        row = receipt(path, job)
        receipts[path.name] = digest(path.with_suffix(".verified"))
        plies += row["plies"]
        for i, (score, _) in enumerate(zip(row["outcomes"], part, strict=True), job["start"]):
            if isinstance(score, str) and score in ("branch_cap", "excluded_branch"):
                omitted[score] += 1
            elif np.shape(score) != (2, 2) or not np.isin(score, [0., .5, 1.]).all():
                raise ValueError("Invalid terminal points")
            else:
                terminal[i, DRAWS.index(job["seed"])] = score
    complete = np.isfinite(terminal).all(axis=(1, 2, 3))
    late = np.array([g["late"] for g in cases])
    groups = [np.flatnonzero(complete & (late == phase)) for phase in (False, True)]
    n = min(map(len, groups))
    if not n:
        raise ValueError("No balanced complete sample")
    ids = np.sort(np.concatenate([g[:n] for g in groups]))
    kept = [cases[i] for i in ids]
    data, rows = pairs.inputs([history(g, audit=True) for g in kept])
    indices = [[[m.uci() for _, m in legal].index(u) for u in g["moves"]]
               for g, legal in zip(kept, rows, strict=True)]
    data.update(indices=np.array(indices, np.int32), student=np.array([g["student"] for g in kept], np.int32),
                game=np.array([g["game"] for g in kept], np.int32), terminal=terminal[ids], late=late[ids])
    if (len(set(data["game"])) != len(ids) or len({x.tobytes() for x in data["x"]}) != len(ids)
            or not np.array_equal(np.count_nonzero(data["x"], axis=1) <= 12, data["late"])):
        raise ValueError("Invalid game, placement or stratum")
    return data, dict(receipts=receipts, plies=plies, omitted_draws=dict(omitted),
                      incomplete=int((~complete).sum()), surplus=int(complete.sum() - len(ids)),
                      retained=len(ids), effects=effects(data["terminal"], data["student"], data["late"]))
