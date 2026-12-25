"""Count independent opportunities to improve a frozen Book policy. No labels are exported."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import chess
import chess.syzygy
import numpy as np

from benchmarks.data import finish_positions, v64_queen, v64_rl, v66_exclusions as masks
from benchmarks.data.rev2_cache import check
from benchmarks.data.v64_queen import INF
from benchmarks.evaluation import conversion, rev2_matches as arena, v66, v66_games, v66_queen
from benchmarks.evaluation.rev2_matches import digest, read, save
from gep.board import encode_fen


def layers(graph, action, stop=lambda: None):
    """Shortest worst-case mate with at most k changes to the frozen attack.

    At a live defender node every legal reply must work. A change spends
    one unit on that path. Pad stays infinite even when the queen is lost.
    """
    attack, defend = graph["attack"], graph["defend"]
    a, d = v64_queen.solve(graph, action, stop)
    yield 0, a, d
    live = defend[:, 0] >= 0
    for k in range(1, INF//2 + 1):
        if np.array_equal(a, graph["optimal_a"]) and np.array_equal(d, graph["optimal_d"]):
            return
        previous = d[attack].min(1)
        # Starting at the longer ranks for k-1 is safe. The operator
        # only shortens them and every finite rank has a mate witness.
        for _ in range(INF//2 + 1):
            stop()
            a = np.minimum(1 + np.minimum(d[action], previous), INF)
            worst = np.where(defend < 0, 0, a[defend]).max(1)
            new = np.where(live, np.minimum(1+worst, INF), d)
            if (new > d).any() or (a < graph["optimal_a"]).any() or (new < graph["optimal_d"]).any():
                raise ValueError("Invalid intervention ranks")
            if np.array_equal(new, d):
                break
            d = new
        else:
            raise RuntimeError("Ranks did not converge")
        yield k, a, d
    if not (np.array_equal(a, graph["optimal_a"]) and np.array_equal(d, graph["optimal_d"])):
        raise ValueError("Full intervention does not recover optimal play")


def classify(graph, action, stop=lambda: None):
    """At minimum budget, does keeping the first move fail against some defense?"""
    cost = np.full(len(action), -1, np.int16)
    must = np.zeros(len(action), bool)
    choices = np.zeros(len(action), np.int16)
    last = None
    for k, a, d in layers(graph, action, stop):
        new = (a < INF) & (cost < 0)
        cost[new] = k
        if k:
            must[new] = d[action[new]] >= INF - 1
            options = last[graph["attack"][new]] < INF - 1
            choices[new] = options.sum(1)
            if (choices[must] < 1).any():
                raise ValueError("Missing rescue")
        else:
            frozen = a, d
        last = d
    if not np.array_equal(cost >= 0, graph["optimal_a"] < INF):
        raise ValueError("A winning state was missed")
    return cost, must, choices, frozen


def counts(raw, groups, allowed, unseen):
    """Report both held-out filtering and the stricter fresh pretraining subset."""
    result = {}
    for name, mask in (("raw", raw), ("usable", raw & allowed), ("fresh", raw & allowed & unseen)):
        result[name] = dict(positions=int(mask.sum()), families=len(np.unique(groups[mask])))
    return result


def queen(work, deny, seen):
    graph = v66_queen.graph_at(work)
    table = v66_queen.infer(work)
    if not np.array_equal(table["action"][0], table["action"][1]):
        raise ValueError("Solve each attacker color separately")
    action = table["action"][0]
    cost, must, choices, frozen = classify(graph, action, lambda: v66.guard(work))
    for arr, key in zip(frozen, ("a", "d")):
        np.testing.assert_array_equal(arr, table[key][0])
    ids = np.flatnonzero(cost >= 0)
    groups = np.append(graph["groups"], -1)
    unique, index = np.unique(groups[ids], return_index=True)
    eligible, novel = set(), set()
    for i, g in zip(ids[index], unique):
        x = np.zeros(64, np.uint8)
        x[[i//4096, i//64 % 64, i % 64]] = [6, 5, 12]
        if masks.eligible(x, deny):
            eligible.add(g)
        if finish_positions.family(x) not in seen:
            novel.add(g)
    compatible = np.isin(groups, graph["pool"])
    allowed = compatible & np.isin(groups, list(eligible))
    unseen = np.isin(groups, list(novel))
    preserved = graph["optimal_d"][action] < INF-1
    result = {}
    for k in range(int(cost.max())+1):
        exact = cost == k
        stats = lambda mask: counts(exact & mask, groups, allowed, unseen)
        row = dict(all=stats(exact))
        if k:
            row.update(must_change=stats(must), can_wait=stats(~must),
                       unique_rescue=stats(must & (choices == 1)),
                       theoretical_win=stats(must & preserved))
        result[str(k)] = row
    # Keep buckets disjoint for a possible future experiment. Give rarer
    # lessons priority in families where reflections change the policy.
    assigned, taken = {}, set()
    for name, mask in (("3+", cost >= 3), ("2", cost == 2), ("1", cost == 1), ("0", cost == 0)):
        valid = allowed & unseen & mask & (must | (cost == 0))
        used = set(groups[valid]) - taken
        taken.update(used)
        assigned[name] = len(used)
    return dict(input=digest(work/"v66/queen/solve.json"), states=len(ids), families=len(unique),
                v64_pool=len(graph["pool"]), costs=result, disjoint_fresh=assigned,
                all_mandatory=counts(must, groups, allowed, unseen))


def quiet(board, tb):
    """Quiet K+P v K choices with an exact WDL swing for the side to move."""
    if not board.is_valid() or board.is_check():
        return
    moves = list(board.legal_moves)
    if len(moves) < 2 or any(board.is_capture(m) or m.promotion for m in moves):
        return
    scores = {}
    for m in moves:
        board.push(m)
        try:
            if board.is_check():
                return
            scores[m] = -conversion._wdl(board, tb)
        finally:
            board.pop()
    best = max(scores.values())
    if min(scores.values()) < best:
        if best != conversion._wdl(board, tb):
            raise ValueError("WDL mismatch")
        return best, {m for m in moves if scores[m] == best}


def pawns(work, deny, seen, stop):
    """Enumerate one file reflection, with a white pawn, at both turns."""
    tables = work/"v46/tables"
    for name, sha in read(check(work/v66.cases.TABLES, v66.cases.SOURCES[v66.cases.TABLES])).items():
        check(tables/name, sha)
    moves, _ = v66_games.load(work, (v66.player(work, "180m"), 2), stop)
    counts, unique, pending = Counter(), defaultdict(set), []

    def add(name, kind, key):
        counts[name, kind] += 1
        unique[name, kind].add(key)

    def flush():
        if pending:
            decisions = moves([r[0] for r in pending])
            for (_, correct, name, key), move in zip(pending, decisions, strict=True):
                if move not in correct:
                    add(name, "missed", key)
                    if key not in seen:
                        add(name, "missed_fresh", key)
            pending.clear()

    with chess.syzygy.open_tablebase(str(tables)) as tb:
        for sq in range(8, 56):
            if chess.square_file(sq) >= 4:
                continue
            for wk in range(64):
                if wk == sq:
                    continue
                stop()
                for bk in range(64):
                    if bk == sq or chess.square_distance(wk, bk) <= 1:
                        continue
                    board = chess.Board.empty()
                    for square, sym in ((wk, "K"), (sq, "P"), (bk, "k")):
                        board.set_piece_at(square, chess.Piece.from_symbol(sym))
                    for turn in (True, False):
                        board.turn = turn
                        result = quiet(board, tb)
                        if result is None:
                            continue
                        best, correct = result
                        name = "win" if best == 2 else "draw"
                        x = encode_fen(board.fen())[0]
                        key = finish_positions.family(x)
                        add(name, "raw", key)
                        if not masks.eligible(x, deny):
                            continue
                        add(name, "usable", key)
                        if key not in seen:
                            add(name, "fresh", key)
                        pending.append((board.copy(), correct, name, key))
                        if len(pending) == 60:
                            flush()
            print("Pawn file and rank", chess.square_name(sq), len(unique["win", "usable"]),
                  len(unique["draw", "usable"]), flush=True)
    flush()
    return {name: {kind: dict(positions=counts[name, kind], families=len(unique[name, kind]))
                   for kind in ("raw", "usable", "fresh", "missed", "missed_fresh")}
            for name in ("win", "draw")}


def forced_suffix(game):
    """Witness a mate after a recorded move under every legal defense.

    Only a singleton reply at *each* subsequent defender turn qualifies.
    Alternative attacking choices have no negative label.
    """
    if game["reason"] != "CHECKMATE":
        return
    board = chess.Board()
    for move in game["line"]:
        board.push_uci(move)
    if not board.is_checkmate():
        raise ValueError("Missing mate")
    winner = not board.turn
    for i in range(len(game["line"])-1, game["opening_plies"]-1, -1):
        move = board.pop()
        if board.turn == winner:
            if board.legal_moves.count() >= 2:
                yield board.copy(stack=False), move, (len(game["line"])-i+1)//2
        elif board.legal_moves.count() != 1:
            return


def finishes(work, deny, stop):
    """Replay the common parent stream used by the V64 stale controls."""
    ledger, total, mates = [], 0, 0
    families, sources, rows, pending = defaultdict(set), defaultdict(set), Counter(), []
    moves, _ = v66_games.load(work, (v66.player(work, "180m"), 2), stop)

    def record(k, key, source):
        families[k].add(key)
        sources[k].add(source)
        rows[k] += 1

    def flush():
        if pending:
            choices = moves([r[0] for r in pending])
            for (_, witness, k, key, source), move in zip(pending, choices, strict=True):
                if move != witness:
                    record((k, "different"), key, source)
            pending.clear()

    for r in range(1, 5):
        folder = work/f"v64/rl/run/round-{r}/games-parent"
        for start in range(0, 512, 32):
            stop()
            file = folder/f"games-{start:04d}.json"
            row = read(file)
            ledger.append(digest(file))
            games, spec = row["games"], row["spec"]
            lines = [g["line"][:g["opening_plies"]] for g in games[::2]]
            if (len(lines) != 32 or row["sha256"] != v64_rl.stamp(games)
                    or spec["start"] != start or spec["prefixes"] != v64_rl.stamp(lines)
                    or spec["generator"] != v64_rl.MODELS[v64_rl.PARENT] or spec["cap"] != 320):
                raise ValueError("Wrong historical games")
            arena.replay(games, lines, 320, start)
            for game in games:
                source = total
                total += 1
                mates += game["reason"] == "CHECKMATE"
                for board, move, k in forced_suffix(game):
                    x = encode_fen(board.fen())[0]
                    key = finish_positions.family(x)
                    record((k, "raw"), key, source)
                    if masks.eligible(x, deny):
                        record((k, "usable"), key, source)
                        pending.append((board, move, k, key, source))
                        if len(pending) == 60:
                            flush()
        print("Verified", total, "historical games", flush=True)
    flush()
    summary = {}
    for k in sorted({n for n, _ in rows}):
        summary[str(k)] = {name: dict(positions=rows[k, name], families=len(families[k, name]),
                                     games=len(sources[k, name]))
                           for name in ("raw", "usable", "different")}
    multi = [k for k, key in rows if key == "usable" and k >= 2]
    return dict(games=total, mates=mates, inputs=v64_rl.stamp(ledger), by_moves=summary,
                multi_families=len(set().union(*(families[k, "usable"] for k in multi))),
                multi_games=len(set().union(*(sources[k, "usable"] for k in multi))))


def main(work):
    v66_games.cpu()
    stop = lambda: v66.guard(work)
    stop()
    deny = masks.blocked(work)
    seen = masks.prior(work)
    folder = work/"v66/lessons"
    spec = dict(source=digest(Path(__file__)), masks=digest(Path(masks.__file__)),
                prior=digest(folder/"prior.json"), blocked=len(deny), weights=digest(v66.player(work, "180m")))
    save(folder/"spec.json", spec)
    for name, count in (("queen", lambda: queen(work, deny, seen)),
                        ("pawns", lambda: pawns(work, deny, seen, stop)),
                        ("finishes", lambda: finishes(work, deny, stop))):
        stop()
        file = folder/(name+".json")
        if not file.exists():
            save(file, dict(spec=digest(folder/"spec.json"), **count()))
        if read(file)["spec"] != digest(folder/"spec.json"):
            raise ValueError("Invalid lesson receipt")
        print(name, read(file), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=v66.WORK)
    main(p.parse_args().work.resolve())
