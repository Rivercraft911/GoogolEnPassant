"""Resume three matched continuations from the first visit to a repeated position.

Only the initial intervention differs. After it, the original pair of frozen
policies play greedily, with full history for the referee.
"""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import chess

from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_suites import key_at
from benchmarks.data.v64_repr import guard
from benchmarks.data.v64_repr_branches import ARMS, PLAN, prepare
from benchmarks.evaluation import rev2_matches as matches
from benchmarks.evaluation.v64_repr_history import REPEAT, SOURCE, SOURCE_PATH, records, repeated


PIN = "1904e42e182ea4bd0411c28ad5d283a36c3267e1f1277f85f1553b96fd7b7c82"
CHUNK = 64


def groups(work):
    spec = matches.read(check(PLAN, PIN))
    if (spec != prepare(work) or spec["source"] != SOURCE or spec["arms"] != list(ARMS)
            or spec["resamples"] != matches.DRAWS or spec["bootstrap_seed"] != matches.SEED):
        raise ValueError("Different preselected moves or bootstrap")
    path = work / "v64/repr/branches/selection.json"
    selected = matches.read(check(path, spec["selection"]))
    by_id = {(r["rival"], r["seed"], r["ordinal"]):r for r in selected}
    result = {}
    for rival, seed, games in records(work):
        entries = []
        for j, game in enumerate(games):
            row = by_id.pop((rival, seed, j), None)
            if row is None:
                continue
            board, _, suffix = repeated(game)
            cap = spec["cap_after_opening"] + game["opening_plies"] - row["ply"]
            if (row["ply"] != len(board.move_stack) or suffix[0] != row["moves"]["original"]
                    or len(set(row["moves"].values())) != len(ARMS) or cap < 1):
                raise ValueError("Wrong intervention point")
            family = key_at(game["line"], 4).hex()
            entries.append((row, board, cap, game["line"][row["ply"]:], family))
        result[rival, seed] = entries
    if by_id or sum(map(len, result.values())) != spec["decisions"]:
        raise ValueError("Incomplete sample")
    return result


def models(work):
    source = matches.read(check(SOURCE_PATH, SOURCE))
    players = {}
    for rival, path, stamp in (("l1", "v23/kilroy/weights.safetensors", matches.L1),
                               ("pawn", "weights/pawn-1m.safetensors", matches.PAWN)):
        players[rival] = matches.load(check(work / path, stamp))[0]
        for row in source["scores"][f"book-vs-{rival}"]["10"]["by_seed"]:
            seed = row["seed"]
            folder = (work / f"v61/runs/confirm/book-candidate-{seed}" if seed < 6300
                      else work / f"v63/book-controls/models/echo-{seed}")
            weights = check(folder / "model.safetensors", row["weights"])
            if seed not in players:
                players[seed], info = matches.load(weights)
                if (info["seed"], info["params"], info["positions"]) != (seed, 982214, 10_000_000):
                    raise ValueError("Wrong Book checkpoint")
    return players


def step(board, move, line, cap):
    if (not move or not board.is_legal(move) or move.promotion not in (None, chess.QUEEN)
            or len(line) >= cap):
        raise ValueError("Invalid move or cap")
    board.push(move)
    line.append(move.uci())
    end = board.outcome(claim_draw=True)
    if end or len(line) == cap:
        return dict(line=line, result=end.result() if end else "*",
                    reason=end.termination.name if end else "PLY_LIMIT")
    return None


def play(entries, players, stop):
    """Play in relative turns. All starts are on Book's turn, even with mixed colors."""
    timing = Counter()
    started = perf_counter()
    live, finished = {}, {}
    for i, (row, root, cap, _, _) in enumerate(entries):
        for arm in ARMS:
            board, line = root.copy(), []
            result = step(board, board.parse_uci(row["moves"][arm]), line, cap)
            if result is None:
                live[i, arm] = (board, line, cap)
            else:
                finished[i, arm] = result
    turn = 1
    while live:
        stop()
        role = "rival" if turn else "book"
        ids = list(live)
        for base in range(0, len(ids), CHUNK):
            keys = ids[base:base+CHUNK]
            before = perf_counter()
            moves = players[turn]([live[k][0].copy() for k in keys])
            after = perf_counter()
            timing[role+"_policy_s"] += after - before
            timing[role+"_moves"] += len(moves)
            timing[role+"_batches"] += 1
            for key, move in zip(keys, moves, strict=True):
                board, line, cap = live[key]
                result = step(board, move, line, cap)
                if result is not None:
                    finished[key] = result
                    del live[key]
            timing["referee_s"] += perf_counter() - after
        turn ^= 1
    rows = [{arm:finished[i, arm] for arm in ARMS} for i in range(len(entries))]
    timing["play_s"] = perf_counter()-started
    return rows, timing


def verify(entries, rows):
    """Independently enforce original lines, branch interventions and endings."""
    for entry, arms in zip(entries, rows, strict=True):
        row, root, cap, original, _ = entry
        if set(arms) != set(ARMS) or arms["original"] != dict(
                line=original, result="1/2-1/2", reason=REPEAT):
            raise ValueError("Failed to reproduce original line")
        for arm, result in arms.items():
            line = result["line"]
            if not 1 <= len(line) <= cap or line[0] != row["moves"][arm]:
                raise ValueError("Wrong first move or line length")
            board = root.copy()
            end = None
            for uci in line:
                if end:
                    raise ValueError("Continued after game ended")
                move = board.push_uci(uci)
                if not move or move.promotion not in (None, chess.QUEEN):
                    raise ValueError("Unexpected promotion or null move")
                end = board.outcome(claim_draw=True)
            expected = (end.result(), end.termination.name) if end else ("*", "PLY_LIMIT")
            if (not end and len(line) != cap) or (result["result"], result["reason"]) != expected:
                raise ValueError("Inconsistent result")


def run(work):
    start = perf_counter()
    guard(work)
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    jobs = groups(work)
    loaded = perf_counter()
    players = models(work)
    ready = perf_counter()
    path = work / "v64/repr/branches"
    output, times = {}, {}
    for (rival, seed), entries in jobs.items():
        guard(work)
        name = f"{rival}-{seed}"
        clock = perf_counter()
        picks = players[seed]([e[1].copy() for e in entries])
        if [m.uci() for m in picks] != [e[0]["moves"]["original"] for e in entries]:
            raise ValueError("Original Book would choose a different move")
        checked = perf_counter()
        rows, timing = play(entries, (players[seed], players[rival]), lambda: guard(work))
        finished = perf_counter()
        verify(entries, rows)
        times[name] = dict(timing, games=3*len(rows), check_first_s=checked-clock,
                           verify_s=perf_counter()-finished)
        output[name] = rows
        print(name, len(rows), "triples", round(timing["play_s"], 2), "play seconds", flush=True)
    guard(work)
    dest = path / "games.json"
    matches.save(dest, dict(plan=PIN, games=output))
    stamp = matches.digest(dest)
    receipt = dict(plan=PIN, games=stamp, mlx=mx.__version__, chess=chess.__version__,
                   device="cpu", max_batch=CHUNK, source_s=loaded-start, load_models_s=ready-loaded,
                   batches=times, total_s=perf_counter()-start)
    k = len(list(path.glob("timing-*.json")))
    matches.save(path / f"timing-{k:03}.json", receipt)
    print("Wall seconds", round(receipt["total_s"], 2), "games", stamp, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    run(parser.parse_args().work.resolve())
