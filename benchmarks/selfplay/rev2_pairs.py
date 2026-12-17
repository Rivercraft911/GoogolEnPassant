"""Sample matched continuations for two policy proposals on fresh Blunder games.

Run on CPU with --release ../releases/v1.0.0 --rows 128 --out NEW_DIR.
Repeat --exclude for protected NPZ placements or previous pairs.npz files.
Repeat --holdout for JSON books of UCI histories, optionally in a "uci" field.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import chess
import numpy as np

from benchmarks.data.game_split import _placement
from gep.board import encode_boards, encode_fen, legal_moves


CAP = 320
RIVALS = ("book", "blunder")
HORIZONS = (2, 8)


def placement(board):
    return _placement(encode_fen(board.fen())[0])


def exclusions(exclude, holdout):
    blocked = set()
    for path in exclude:
        with np.load(path, allow_pickle=False) as archive:
            for key in ("x", "prefix_x", "opening_x"):
                if key != "x" and key not in archive:
                    continue
                x = archive[key]
                if (x.ndim != 2 or x.shape[1] != 64 or x.dtype.kind not in "ui"
                        or (x < 0).any() or (x > 12).any()):
                    raise ValueError(f"Invalid {key} placements in {path}")
                blocked.update(map(_placement, x))
    for path in holdout:
        for row in json.loads(path.read_text()):
            line = row["uci"] if isinstance(row, dict) else row
            if not isinstance(line, list) or len(line) < 4:
                raise ValueError("Holdout histories need at least four plies")
            board = chess.Board()
            for ply, uci in enumerate(line, 1):
                if not board.push_uci(uci) or board.outcome(claim_draw=True):
                    raise ValueError(f"Invalid opening in {path}")
                if ply in (4, 10, len(line)):
                    blocked.add(placement(board))
    return blocked


def inputs(boards):
    x, aux, flips = encode_boards(boards)
    rows = [legal_moves(b, f) for b, f in zip(boards, flips, strict=True)]
    counts = np.array(list(map(len, rows)))
    if not counts.min():
        raise ValueError("Expected live boards")
    m = np.zeros((len(rows), counts.max(), 2), dtype=np.int32)
    for i, row in enumerate(rows):
        m[i, :len(row)] = [divmod(k, 64) for k, _ in row]
    legal = np.arange(m.shape[1]) < counts[:, None]
    return dict(x=x, aux=aux, m=m, legal=legal), rows


def evaluate(player, data):
    logits, values = player(data)
    z = np.where(data["legal"], np.asarray(logits, dtype=np.float64), -np.inf)
    if (not np.isfinite(z[data["legal"]]).all() or not np.isfinite(values).all()
            or (values < 0).any() or (values > 1).any()):
        raise ValueError("Invalid policy or value")
    return z, values


def sample(logits, draws, temperature):
    weights = np.exp((logits - logits.max(1, keepdims=True)) / temperature)
    cdf = weights.cumsum(axis=1)
    return (cdf / cdf[:, -1:] <= np.asarray(draws)[:, None]).sum(axis=1)


def rng(seed, game, stream):
    return np.random.default_rng([seed, game, stream])


@dataclass
class Root:
    game: int
    board: chess.Board
    prefix_x: np.ndarray
    opening_x: np.ndarray


def sources(blunder, ids, seed, blocked, used, need, counts):
    """Sample one eligible ply uniformly within a needed stratum of each game."""
    live = {i: chess.Board() for i in ids}
    draws = {i: rng(seed, i, 0).random(CAP) for i in ids}
    options = {i: ([], []) for i in ids}
    prefixes, openings = {}, {}
    finished = {}
    for ply in range(CAP):
        if not live:
            break
        data, rows = inputs(list(live.values()))
        logits, _ = evaluate(blunder, data)
        # V61 reserves hundreds of the most common four-ply continuations.
        # Mix broad policy and uniform openings before switching to normal play.
        if ply < 4:
            uniform = np.array(list(live)) % 2 == 0
            logits[uniform] = np.where(data["legal"][uniform], 0., -np.inf)
        temperature = 1.8 if ply < 4 else (1.25 if ply < 10 else .85)
        picks = sample(logits, [draws[i][ply] for i in live], temperature)
        for j, (i, board) in enumerate(list(live.items())):
            x = data["x"][j]
            key = _placement(x)
            if key in blocked or (ply == 10 and key in used):
                counts["excluded_source"] += 1
                del live[i]
                continue
            if ply == 4:
                prefixes[i] = x.copy()
            if ply == 10:
                openings[i] = x.copy()
                used.add(key)
            if ply >= 10 and len(rows[j]) >= 2 and (key not in used or ply == 10):
                options[i][int(board.occupied.bit_count() <= 12)].append(ply)
            board.push(rows[j][picks[j]][1])
            end = board.outcome(claim_draw=True)
            if end is None:
                continue
            del live[i]
            finished[i] = board
    # Process by source id so short games do not get priority in either stratum.
    roots = []
    for i in sorted(finished):
        board = finished[i]
        for phase in (1, 0):
            if not need[phase] or not options[i][phase]:
                continue
            chosen = int(rng(seed, i, 1).choice(options[i][phase]))
            while len(board.move_stack) > chosen:
                board.pop()
            key = placement(board)
            if key in used and chosen != 10:
                counts["duplicate_root"] += 1
                break
            used.add(key)
            roots.append(Root(i, board, prefixes[i], openings[i]))
            need[phase] -= 1
            break
        else:
            counts["no_eligible_root"] += 1
    counts["source_cap"] += len(live)
    return roots


def proposals(players, roots, seed):
    data, rows = inputs([root.board for root in roots])
    blunder = evaluate(players["blunder"], data)[0]
    book = evaluate(players["book"], data)[0].argmax(1)
    top = np.argsort(-blunder, kind="stable", axis=1)[:, :2]
    same = top[:, 0] == book
    top[~same, 1] = book[~same]
    for i, root in enumerate(roots):
        rng(seed, root.game, 2).shuffle(top[i])
    return [[rows[i][k][1] for k in pair] for i, pair in enumerate(top)], same


def continuations(players, roots, moves, seed, batch, blocked, *, cap=CAP, actor="blunder"):
    """The actor continues the original side. Both proposals face the same rival streams."""
    scores = np.full((len(roots), 2, 2, 3), np.nan, dtype=np.float32)
    lines = [[[None, None] for _ in range(2)] for _ in roots]
    draws = {(i, r): rng(seed, root.game, 3 + r).random(cap - 1)
             for i, root in enumerate(roots) for r in range(2)}
    live, rejected = {}, {}
    for i, a, r in np.ndindex(len(roots), 2, 2):
        board = roots[i].board.copy()
        board.push(moves[i][a])
        live[i, a, r] = board

    for ply in range(1, cap + 1):
        groups = {name: [] for name in (*RIVALS, actor)}
        for key, board in list(live.items()):
            i, a, r = key
            end = board.outcome(claim_draw=True)
            if end:
                if placement(board) in blocked:
                    rejected[i] = "excluded_branch"
                point = .5 if end.winner is None else float(end.winner == roots[i].board.turn)
                scores[key][sum(ply > h for h in HORIZONS):] = point
                lines[i][a][r] = dict(moves=[m.uci() for m in board.move_stack[-ply:]],
                                      result=end.result(), reason=end.termination.name)
                del live[key]
            elif ply == cap:
                rejected[i] = "branch_cap"
            else:
                groups[RIVALS[r] if ply % 2 else actor].append(key)
        if not live:
            break
        for name, keys in groups.items():
            for start in range(0, len(keys), batch):
                chunk = keys[start:start + batch]
                data, rows = inputs([live[key] for key in chunk])
                logits, value = evaluate(players[name], data)
                u = [draws[i, r][ply - 1] for i, _, r in chunk]
                for j, key in enumerate(chunk):
                    if _placement(data["x"][j]) in blocked:
                        rejected[key[0]] = "excluded_branch"
                    if ply in HORIZONS:
                        scores[key][HORIZONS.index(ply)] = value[j]
                for j, (key, k) in enumerate(zip(chunk, sample(logits, u, .65), strict=True)):
                    live[key].push(rows[j][k][1])
        if rejected:
            live = {key: board for key, board in live.items() if key[0] not in rejected}
    return scores, lines, rejected


def generate(players, rows, seed, batch, blocked):
    if rows < 2 or rows % 2 or batch < 1 or seed < 0:
        raise ValueError("Expected positive even rows, positive batch and nonnegative seed")
    need = [rows // 2, rows // 2]
    used, counts, kept = set(), Counter(), []
    dropped = []
    while sum(need):
        offset = counts["source_games"]
        if offset >= max(64, 12 * rows):
            raise RuntimeError(f"Too few eligible games: {counts}, missing {need}")
        size = min(batch, sum(need))
        counts["source_games"] += size
        roots = sources(players["blunder"], range(offset, offset + size),
                        seed, blocked, used, need, counts)
        if not roots:
            continue
        moves, fallback = proposals(players, roots, seed)
        scores, lines, rejected = continuations(players, roots, moves, seed, batch, blocked)
        for i, root in enumerate(roots):
            if i in rejected:
                counts[rejected[i]] += 1
                dropped.append(dict(game=root.game, reason=rejected[i]))
                need[int(root.board.occupied.bit_count() <= 12)] += 1
                continue
            if not np.isfinite(scores[i]).all():
                raise ValueError("Missing continuation value")
            kept.append((root, moves[i], scores[i], lines[i], bool(fallback[i])))
        print(f"Retained {len(kept)}/{rows} from {counts['source_games']} games", flush=True)

    np.random.default_rng(seed).shuffle(kept)
    data, support = inputs([item[0].board for item in kept])
    games, indices = [], []
    for (root, moves, _, lines, fallback), row in zip(kept, support, strict=True):
        legal = [move for _, move in row]
        indices.append([legal.index(move) for move in moves])
        games.append(dict(game=root.game, root=[m.uci() for m in root.board.move_stack],
                          moves=[m.uci() for m in moves], fallback=fallback, branches=lines))
    data.update(indices=np.array(indices, dtype=np.int32), scores=np.stack([k[2] for k in kept]),
                prefix_x=np.stack([k[0].prefix_x for k in kept]),
                opening_x=np.stack([k[0].opening_x for k in kept]),
                game=np.array([k[0].game for k in kept], dtype=np.int32),
                endgame=np.count_nonzero(data["x"], axis=1) <= 12)
    return data, games, dict(counts=dict(counts), discarded=dropped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=Path("../releases/v1.0.0"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--seed", type=int, default=6101)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--holdout", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)

    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    from benchmarks.evaluation.family_eval import load_checkpoint
    from gep.training.core import digest, save_json

    def predictor(net):
        def predict(data):
            z, v, _ = net(*(mx.array(data[k]) for k in ("x", "aux", "m", "legal")))
            value = mx.sigmoid(v)
            mx.eval(z, value)
            return np.asarray(z), np.asarray(value)
        return predict

    players, models = {}, {}
    for name, expected in zip(RIVALS, ("book_echo", "echo"), strict=True):
        net, models[name] = load_checkpoint(args.release / f"{name}.safetensors", expected)
        players[name] = predictor(net)
    script_sha256 = digest(__file__)
    sources_sha256 = {str(path): digest(path) for path in args.exclude + args.holdout}
    blocked = exclusions(args.exclude, args.holdout)
    args.out.mkdir(parents=True)
    data, games, audit = generate(players, args.rows, args.seed, args.batch, blocked)
    path = args.out / "pairs.npz"
    np.savez(path, **data)
    histories = args.out / "games.json"
    save_json(histories, games)
    save_json(args.out / "manifest.json", dict(
        seed=args.seed, rows=args.rows, batch=args.batch, models=models,
        cap=CAP, opening_plies=10, rivals=RIVALS, horizons=[*HORIZONS, "terminal"],
        opening="4 plies uniform for even ids or T=1.8 for odd, then 6 plies at T=1.25",
        source_temperature=.85, continuation_temperature=.65, device="cpu",
        blocked=len(blocked), sources_sha256=sources_sha256, script_sha256=script_sha256,
        pairs_sha256=digest(path), games_sha256=digest(histories), **audit))


if __name__ == "__main__":
    main()
