"""Collect full games and verify the behavior probabilities before any policy updates."""
from collections import Counter
from time import monotonic

import chess
import numpy as np

from benchmarks.data.v64_rl import BATCH, CAP, RIVALS, TEMP, infer, row_key, stamp
from benchmarks.evaluation.rev2_matches import read, replay, save
from benchmarks.selfplay.rev2_pairs import inputs
from benchmarks.selfplay.trajectory_arena import _starts
from gep.board import encode_fen, legal_moves


def random_stream(seed, game):
    return np.random.default_rng([seed, game]).random(CAP)


def distribution(logits):
    weights = np.exp((logits - logits.max(1, keepdims=True)) / TEMP)
    return weights / weights.sum(1, keepdims=True)


def block(actor, rivals, lines, start, seed, check):
    """Independent streams per game, color-paired against a deterministic opponent."""
    starts = _starts(lines)
    live = {2*(i+start)+color: board.copy() for i, board in enumerate(starts) for color in (0, 1)}
    draws = {g: random_stream(seed, g) for g in live}
    games = {g: dict(opening=g//2, opening_plies=len(b.move_stack), candidate_white=g%2 == 0,
                     rival=RIVALS[g//2 % 2], actions=[]) for g, b in live.items()}
    for ply in range(CAP):
        if not live:
            break
        groups = {"actor": [], **{k: [] for k in RIVALS}}
        for g, b in live.items():
            groups["actor" if b.turn == games[g]["candidate_white"] else games[g]["rival"]].append(g)
        for name, ids in groups.items():
            for begin in range(0, len(ids), BATCH):
                check()
                chunk = ids[begin:begin+BATCH]
                data, rows = inputs([live[g] for g in chunk])
                acting = name == "actor"
                z, v = infer(actor if acting else rivals[name], data)
                if acting:
                    p = distribution(z)
                    u = np.asarray([draws[g][ply] for g in chunk])
                    picks = (p.cumsum(1) <= u[:, None]).sum(1)
                else:
                    picks = z.argmax(1)
                for i, (g, k) in enumerate(zip(chunk, picks, strict=True)):
                    b = live[g]
                    if acting:
                        games[g]["actions"].append([ply, int(k), float(p[i, k]), float(v[i])])
                    b.push(rows[i][k][1])
                    end = b.outcome(claim_draw=True)
                    if end or ply+1 == CAP:
                        games[g].update(line=[m.uci() for m in b.move_stack],
                                        result=end.result() if end else "*",
                                        reason=end.termination.name if end else "PLY_LIMIT")
                        del live[g]
    return list(games.values())


def collect(path, actor, rivals, lines, seed, actor_sha, check):
    """Resume only complete, hash-checked blocks. Each file has at most 64 games."""
    path.mkdir(exist_ok=True, parents=True)
    start_time = monotonic()
    games, elapsed = [], 0.
    for start in range(0, len(lines), 32):
        check()
        part = lines[start:start+32]
        target = path / f"games-{start:04d}.json"
        spec = dict(start=start, prefixes=stamp(part), generator=actor_sha, seed=seed,
                    temperature=TEMP, cap=CAP, opponents=list(RIVALS))
        if not target.exists():
            t = monotonic()
            played = block(actor, rivals, part, start, seed, check)
            save(target, dict(spec=spec, games=played, sha256=stamp(played), seconds=monotonic()-t))
        saved = read(target)
        if saved["spec"] != spec or saved["sha256"] != stamp(saved["games"]):
            raise ValueError("Rollout conditions or saved histories changed")
        replay(saved["games"], part, CAP, start)
        elapsed += saved["seconds"]
        games.extend(saved["games"])
        print(path.name, len(games), "/", 2*len(lines), "games", round(monotonic()-start_time, 1),
              "s including replay", flush=True)
    return games, elapsed


def outcome(g):
    return {"1-0": float(g["candidate_white"]), "0-1": float(not g["candidate_white"]),
            "1/2-1/2": .5, "*": np.nan}[g["result"]]


def unpack(games, seed, blocked, check):
    """Rebuild every learner observation from UCI. Opponent turns are never eligible."""
    rows, excluded = [], Counter()
    for i, game in enumerate(games):
        check()
        if (game["opening"] != i//2 or game["candidate_white"] is not (i%2 == 0)
                or game["rival"] != RIVALS[i//2 % 2]):
            raise ValueError("Wrong player, opening or rival")
        draws, board = random_stream(seed, i), chess.Board()
        n, used = game["opening_plies"], 0
        for turn, uci in enumerate(game["line"]):
            if turn >= n and board.turn == game["candidate_white"]:
                ply, slot, prob, value = game["actions"][used]
                x, c, e, flip = encode_fen(board.fen())
                legal = legal_moves(board, flip)
                if (ply != turn-n or not 0 <= slot < len(legal) or legal[slot][1].uci() != uci
                        or not 0 < prob <= 1 or not 0 <= value <= 1):
                    raise ValueError("Recorded action does not match its legal slot")
                reason = ("unfinished" if game["result"] == "*" else "forced" if len(legal) == 1
                          else "excluded" if row_key(x) in blocked else "eligible")
                excluded[reason] += 1
                rows.append((i, ply, slot, prob, value, x, [c, e], [k for k, _ in legal],
                             draws[ply], reason == "eligible"))
                used += 1
            board.push_uci(uci)
        if used != len(game["actions"]):
            raise ValueError("Extra logged action")
    if not rows:
        raise ValueError("No actor moves")
    game, ply, slot, prob, value, x, aux, legal, draw, eligible = zip(*rows, strict=True)
    count = np.array([len(a) for a in legal])
    moves = np.zeros((len(rows), count.max(), 2), np.int32)
    for i, row in enumerate(legal):
        moves[i, :len(row)] = [divmod(k, 64) for k in row]
    return dict(game=np.asarray(game, np.int32), ply=np.asarray(ply, np.int32),
                x=np.asarray(x, np.int32), aux=np.asarray(aux, np.int32), m=moves,
                legal=np.arange(moves.shape[1]) < count[:, None], played=np.asarray(slot, np.int32),
                prob=np.asarray(prob), behavior_value=np.asarray(value), draw=np.asarray(draw),
                eligible=np.asarray(eligible)), dict(excluded)


def verify_draws(data, p, values):
    """Allow only small roundoff from a different CPU batch and padding width."""
    row, k = np.arange(len(p)), data["played"]
    if not data["legal"][row, k].all() or not np.isfinite(p).all():
        raise ValueError("Illegal sampled slot or probability")
    cdf = p.cumsum(1)
    upper = cdf[row, k]
    lower = upper - p[row, k]
    distance = np.maximum(0, np.maximum(lower-data["draw"], data["draw"]-upper))
    error = np.max(np.abs(np.log(p[row, k]) - np.log(data["prob"])))
    v_error = np.max(np.abs(values-data["behavior_value"]))
    if not (distance.max() <= 1e-5 and error <= 1e-3 and v_error <= 1e-5):
        raise ValueError(f"Behavior policy mismatch {distance.max()}, {error}, {v_error}")
    return dict(max_cdf_error=float(distance.max()), max_logp_error=float(error),
                max_value_error=float(v_error), near_boundary=int((distance > 0).sum()))


def reference(data, model, check):
    logits = np.empty(data["legal"].shape, np.float32)
    values = np.empty(len(logits), np.float32)
    for i in range(0, len(logits), BATCH):
        check()
        s = slice(i, i+BATCH)
        z, values[s] = infer(model, {k: data[k][s] for k in ("x", "aux", "m", "legal")})
        logits[s] = np.where(data["legal"][s], z, -1e9)
    return logits, values


def records(games, seed, actor, parent, blocked, check):
    start = monotonic()
    data, counts = unpack(games, seed, blocked, check)
    logits, values = reference(data, actor, check)
    audit = verify_draws(data, distribution(logits.astype(np.float64)), values)
    if actor is not parent:
        logits, values = reference(data, parent, check)
    data.update(prior=logits, baseline=values)
    scores = np.array(list(map(outcome, games)))
    ids = data["game"][data["eligible"]]
    turns = np.bincount(ids % 4, minlength=4)
    result = dict(games=len(games), completed=int(np.isfinite(scores).sum()),
                  plies=sum(len(g["line"])-g["opening_plies"] for g in games),
                  results=dict(Counter(str(x) for x in scores)), turns=counts,
                  by_rival_color=turns.tolist(), audit=audit,
                  parent_mse=float(np.mean((values[data["eligible"]]-scores[ids])**2)),
                  constant_mse=float(np.mean((.5-scores[ids])**2)),
                  replay_and_reference_s=monotonic()-start)
    return data, scores, result
