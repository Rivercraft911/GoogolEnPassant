"""Paired Book rollouts with a fixed depth for each game and auditable action probabilities."""
from collections import Counter
from time import monotonic

import chess
import numpy as np

from benchmarks.data import v64_rl as base, v64_rl_rollouts as old, v66_exclusions as masks
from benchmarks.evaluation.rev2_matches import read, replay, save
from benchmarks.selfplay.rev2_pairs import inputs
from benchmarks.selfplay.trajectory_arena import _starts
from gep.board import encode_fen, legal_moves

RIVALS = ("180m", "60m")
ARMS = ("control", "reasoning", "placebo")
SEED = 660101


def assignment(n, high, seed):
    """One of four slots per two openings, each with both colors and both rivals."""
    if n <= 0 or n % 16 or high <= 3:
        raise ValueError("Incomplete template or invalid depth")
    rng = np.random.default_rng(seed)
    return np.repeat(np.concatenate([rng.permutation([2, 3, 3, high]) for _ in range(n//16)]), 4)


def opening_plan(path, parent, deny, count, seed, check):
    if not path.exists():
        lines, reasons = base.prefixes(parent, deny, count, seed, check)
        save(path, dict(lines=lines, rejected=reasons, seed=seed, sha256=base.stamp(lines)))
    record = read(path)
    lines = record["lines"]
    if record["sha256"] != base.stamp(lines) or record["seed"] != seed or len(lines) != count:
        raise ValueError("Invalid opening plan")
    keys = [base.checkpoints(line) for line in lines]
    if (any(len(line) != 10 for line in lines) or len({r[10] for r in keys}) != count
            or max(Counter(r[4] for r in keys).values()) > 8
            or any(not deny.isdisjoint(r.values()) for r in keys)):
        raise ValueError("Invalid or held-out opening")
    return lines


def identity(game, depths):
    return dict(opening=game//2, candidate_white=game%2 == 0, rival=RIVALS[game//2 % 2],
                depth=int(depths[game]))


def block(actors, rivals, lines, start, seed, depths, check):
    starts = _starts(lines)
    live = {2*(start+i)+color: board.copy() for i, board in enumerate(starts) for color in (0, 1)}
    draws = {i: old.random_stream(seed, i) for i in live}
    games = {i: dict(**identity(i, depths), opening_plies=len(b.move_stack), actions=[])
             for i, b in live.items()}
    for ply in range(base.CAP):
        if not live:
            break
        groups = {k: [] for k in (*actors, *RIVALS)}
        for i, b in live.items():
            g = games[i]
            groups[g["depth"] if b.turn == g["candidate_white"] else g["rival"]].append(i)
        for label, ids in groups.items():
            acting = label in actors
            net = actors[label] if acting else rivals[label]
            for begin in range(0, len(ids), base.BATCH):
                check()
                chunk = ids[begin:begin+base.BATCH]
                data, rows = inputs([live[i] for i in chunk])
                z, values = base.infer(net, data)
                if acting:
                    probs = old.distribution(z)
                    u = np.array([draws[i][ply] for i in chunk])
                    moves = (probs.cumsum(1) <= u[:, None]).sum(1)
                else:
                    moves = z.argmax(1)
                for j, (i, slot) in enumerate(zip(chunk, moves, strict=True)):
                    board, game = live[i], games[i]
                    if acting:
                        game["actions"].append([ply, int(slot), float(probs[j, slot]), float(values[j])])
                    board.push(rows[j][slot][1])
                    end = board.outcome(claim_draw=True)
                    if end or ply+1 == base.CAP:
                        game.update(line=[m.uci() for m in board.move_stack],
                                    result=end.result() if end else "*",
                                    reason=end.termination.name if end else "PLY_LIMIT")
                        del live[i]
    return list(games.values())


def collect(folder, actors, rivals, lines, seed, depths, generator, check):
    """Each 32-pair block is either complete and replayable or generated afresh."""
    folder.mkdir(exist_ok=True, parents=True)
    if (len(depths) != 2*len(lines) or set(depths) != set(actors)
            or any(d != net.passes for d, net in actors.items())
            or set(rivals) != set(RIVALS) or any(net.passes != 2 for net in rivals.values())):
        raise ValueError("Incorrect player assignment")
    games, play_s, replay_s = [], 0., 0.
    for start in range(0, len(lines), 32):
        check()
        part = lines[start:start+32]
        path = folder/f"games-{start:04d}.json"
        spec = dict(start=start, seed=seed, generator=generator, prefixes=base.stamp(part),
                    depths=depths[2*start:2*(start+len(part))].tolist(), opponents=list(RIVALS),
                    temperature=base.TEMP, cap=base.CAP)
        if not path.exists():
            t = monotonic()
            played = block(actors, rivals, part, start, seed, depths, check)
            save(path, dict(spec=spec, games=played, sha256=base.stamp(played), seconds=monotonic()-t))
        t = monotonic()
        saved = read(path)
        played = saved["games"]
        if saved["spec"] != spec or saved["sha256"] != base.stamp(played):
            raise ValueError("Different rollout")
        replay(played, part, base.CAP, start)
        for j, g in enumerate(played, 2*start):
            if any(g[k] != v for k, v in identity(j, depths).items()):
                raise ValueError("Wrong learner depth, rival or seat")
        games.extend(played)
        play_s += saved["seconds"]
        replay_s += monotonic()-t
        print(folder.name, len(games), "/", 2*len(lines), "games", round(play_s, 1), "s", flush=True)
    return games, dict(play_s=play_s, replay_s=replay_s, histories=base.stamp(games))


def unpack(games, seed, deny, check):
    """Independently recover every learner move and exclude protected placements."""
    rows, counts = [], Counter()
    for i, g in enumerate(games):
        check()
        n, used, board = g["opening_plies"], 0, chess.Board()
        draws = old.random_stream(seed, i)
        for j, uci in enumerate(g["line"]):
            if j >= n and board.turn == g["candidate_white"]:
                ply, k, p, v = g["actions"][used]
                x, c, e, flip = encode_fen(board.fen())
                legal = legal_moves(board, flip)
                if (ply != j-n or not 0 <= k < len(legal) or legal[k][1].uci() != uci
                        or not 0 < p <= 1 or not 0 <= v <= 1):
                    raise ValueError("Action ledger does not match game")
                reason = ("unfinished" if g["result"] == "*" else "forced" if len(legal) == 1
                          else "excluded" if not masks.eligible(x, deny) else "eligible")
                counts[reason] += 1
                rows.append((i, ply, k, p, v, x, [c, e], [divmod(m, 64) for m, _ in legal],
                             draws[ply], reason == "eligible"))
                used += 1
            board.push_uci(uci)
        if len(g["actions"]) != used:
            raise ValueError("Extra learner action")
    game, ply, slots, probs, values, x, aux, moves, draw, use = zip(*rows, strict=True)
    count = np.array(list(map(len, moves)))
    m = np.zeros((len(rows), count.max(), 2), np.int32)
    for i, row in enumerate(moves):
        m[i, :len(row)] = row
    return dict(game=np.array(game, np.int32), ply=np.array(ply, np.int32), played=np.array(slots, np.int32),
                x=np.array(x, np.int32), aux=np.array(aux, np.int32), m=m,
                legal=np.arange(m.shape[1]) < count[:, None], prob=np.array(probs),
                behavior_value=np.array(values), draw=np.array(draw), eligible=np.array(use)), dict(counts)


def records(games, seed, actors, parent, deny, check):
    """Verify every probability at the actual depth. Always anchor to frozen two-pass Book."""
    t = monotonic()
    scores = np.array([old.outcome(g) for g in games])
    completed = int(np.isfinite(scores).sum())
    if completed < .9*len(games) or parent.passes != 2:
        raise ValueError("Low completion rate or invalid anchor")
    data, counts = unpack(games, seed, deny, check)
    prior, baseline = old.reference(data, parent, check)
    depths = np.array([g["depth"] for g in games])
    audits = {}
    for d, model in actors.items():
        ids = np.flatnonzero(depths[data["game"]] == d)
        part = {k: v[ids] for k, v in data.items()}
        if model is parent:
            z, v = prior[ids], baseline[ids]
        else:
            z, v = old.reference(part, model, check)
        audits[str(d)] = old.verify_draws(part, old.distribution(z.astype(np.float64)), v)
    data.update(prior=prior, baseline=baseline)
    by_depth = {}
    for d in actors:
        ids = depths == d
        turns = ids[data["game"]]
        by_depth[str(d)] = dict(games=int(ids.sum()), results=dict(Counter(map(str, scores[ids]))),
                                plies=int(turns.sum()), eligible=int(data["eligible"][turns].sum()))
    stats = dict(games=len(games), completed=completed, turns=counts, audit=audits, by_depth=by_depth,
                 plies=sum(len(g["line"])-g["opening_plies"] for g in games), reference_s=monotonic()-t)
    return data, scores, stats
