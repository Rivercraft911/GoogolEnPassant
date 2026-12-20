"""Greedy CPU matches on a JSON list of distinct opening histories.

    python -m benchmarks.evaluation.rev2_matches --candidate A --opponent B --openings BOOK --out RUN
    python -m benchmarks.evaluation.rev2_matches --candidate A --stockfish ENGINE --nodes 64 --openings BOOK --out RUN
    python -m benchmarks.evaluation.rev2_matches --aggregate RUN1 RUN2 --openings BOOK --out TOTAL

Rerun an interrupted match with identical arguments to reuse its verified blocks.
Use the V23 numeric releases for Pawn and L1-long. Other weights need their JSON record.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile

import chess
import numpy as np

from benchmarks.data.game_split import _opening
from benchmarks.selfplay import trajectory_arena as arena


BLOCK = 32
SEED, DRAWS = 9396148, 20_000
# V23 numeric_sha256, also recorded in benchmarks/results/v23-references.json.
PAWN = "330720d3a321d8572cc6a805634c88c74c4cfb7fa348c944172b60c9a516f16e"
L1 = "ef6d02044a3ef31c5ebc8de46e9f258fffe9c6c259b03dae4f0e138f2312f302"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    """Publish a complete file once, even if another worker finishes the same block."""
    with tempfile.NamedTemporaryFile("w", dir=path.parent) as f:
        json.dump(value, f, allow_nan=False, indent=2)
        f.write("\n")
        f.flush()
        try:
            path.hardlink_to(f.name)
        except FileExistsError:
            if read(path) != value:
                raise ValueError(f"Different existing match data in {path}")


def l1_long(path, *, square_logits=False, attention=None):
    """L1-long from KilroyHere/chess-nn. Adapted from the independent V23/V36 CPU policy."""
    import mlx.core as mx
    import mlx.nn as nn
    from gep.models.backbone import BETWEEN, REL, _DIAG, _KING, _KNIGHT, _ORTH, _pressure

    w = mx.load(str(path))

    def norm(x, key):
        return mx.fast.rms_norm(x, w[key + ".weight"], eps=1e-5)

    def linear(x, key):
        return x @ w[key + ".weight"].T + w.get(key + ".bias", 0.)

    def relations(p):
        occupancy = mx.stack([(p > 0) & (p <= 6), p >= 7], axis=1)
        us, them = (occupancy.astype(mx.float32) @ BETWEEN).reshape(-1, 2, 64, 64).transpose(1, 0, 2, 3)
        clear, single = us + them == 0, us + them == 1
        attacks = _pressure(p[:, :, None], clear, slice(None))
        planes = [ray & clear for ray in (_ORTH, _DIAG)]
        planes.extend(ray & single & (side == 1) for ray in (_ORTH, _DIAG) for side in (us, them))
        planes.extend([mx.broadcast_to(mask, clear.shape) for mask in (_KNIGHT, _KING)])
        planes.extend([attacks, attacks.transpose(0, 2, 1)])
        return mx.stack(planes, axis=2).astype(mx.float32)

    def policy(pieces, aux):
        n = len(pieces)
        state = w["castle.weight"][aux[:, 0]] + w["ep.weight"][aux[:, 1]]
        x = w["piece.weight"][pieces] + w["square"] + state[:, None]
        rays = relations(pieces)
        for i in range(14):
            key = f"blocks.{i}."
            qkv = linear(norm(x, key + "n1"), key + "qkv").reshape(n, 64, 3, 8, 10)
            q, k, v = qkv.transpose(2, 0, 3, 1, 4)
            q, k = norm(q, key + "qn"), norm(k, key + "kn")
            offset = w[key + "rel"].reshape(8, 225)[:, 224 - REL].reshape(1, 8, 64, 64)
            mix = q @ w[key + "rk"].transpose(0, 2, 1)
            if attention is None:
                bias = offset + (mix.transpose(0, 2, 1, 3) @ rays).transpose(0, 2, 1, 3) * 10**-.5
                a = mx.softmax((q @ k.transpose(0, 1, 3, 2)) * 10**-.5 + bias, axis=-1) @ v
            else:
                a = attention(q, k, v, mix, rays, offset)
            x = x + linear(a.transpose(0, 2, 1, 3).reshape(n, 64, 80), key + "proj")
            g, h = mx.split(linear(norm(x, key + "n2"), key + "up"), 2, axis=-1)
            x = x + linear(nn.silu(g) * h, key + "down")
        x = norm(x, "norm")
        return (linear(x, "pq") @ linear(x, "pk").transpose(0, 2, 1)) * 32**-.5

    def model(pieces, aux, moves, legal):
        scores = policy(pieces, aux)
        ids = 64 * moves[:, :, 0] + moves[:, :, 1]
        return mx.take_along_axis(scores.reshape(len(pieces), 4096), ids, axis=1), None, None
    return policy if square_logits else model


def load(path):
    from benchmarks.evaluation.family_eval import load_checkpoint
    from benchmarks.selfplay.half_arena import choices
    from gep.models.backbone import count_params
    from gep.play import load_player

    sha = digest(path)
    sidecar = path.with_suffix(".json")
    if sha == L1:
        model = l1_long(path)
        info = dict(inference="L1-long", params=981889, weights_sha256=sha)
    elif sha == PAWN:
        model = load_player(path, arch="pawn")
        info = dict(inference="Pawn", params=count_params(model), weights_sha256=sha)
    elif (record := read(sidecar)).get("inference") == "rev2":
        from benchmarks.training.rev2 import load_model
        model = load_model(path)
        info = {k: record[k] for k in ("inference", "size", "variant", "passes", "params", "seed",
                                      "positions", "blend", "batch", "steps", "teacher_adjustment",
                                      "auxiliary", "auxiliary_weight", "arm", "forecast_sha256",
                                      "teacher_export", "labels_sha256", "weights_sha256") if k in record}
        info.update(metadata_sha256=digest(sidecar))
    else:
        model, info = load_checkpoint(path)
    if info["weights_sha256"] != sha:
        raise ValueError(f"Checkpoint changed while loading {path}")
    return lambda boards: list(choices(model, boards)), info


def book(path):
    lines = read(path)
    arena._starts(lines)
    keys = {_opening(dict(line=line, opening_plies=len(line))) for line in lines}
    if len(keys) != len(lines):
        raise ValueError("Repeated opening family")
    return lines


def replay(games, lines, cap, start=0, *, engine_opponent=False):
    """Independently verify the exact seats, book, termination and result from UCI."""
    if len(games) != 2 * len(lines):
        raise ValueError("Incomplete opening pairs")
    for j, g in enumerate(games):
        opening = lines[j // 2]
        line, n = g["line"], len(opening)
        if (type(g["opening"]) is not int or g["opening"] != start + j // 2
                or g["candidate_white"] is not (j % 2 == 0) or type(g["opening_plies"]) is not int
                or g["opening_plies"] != n or line[:n] != opening or not n < len(line) <= n + cap):
            raise ValueError("Wrong opening, length or seat")
        b = chess.Board()
        end = None
        for ply, uci in enumerate(line):
            if end:
                raise ValueError("Move after termination")
            move = b.parse_uci(uci)
            neural = not engine_opponent or b.turn == g["candidate_white"]
            if (not move or move.uci() != uci
                    or (ply >= n and neural and move.promotion not in (None, chess.QUEEN))):
                raise ValueError("Unexpected move")
            b.push(move)
            end = b.outcome(claim_draw=True)
        if not end and len(line) != n + cap:
            raise ValueError("Stopped before cap")
        expected = (end.result(), end.termination.name) if end else ("*", "PLY_LIMIT")
        if (g["result"], g["reason"]) != expected:
            raise ValueError("Incorrect result or termination")


def grouped_interval(bounds, families):
    """Draw whole families and weight their member openings equally within each draw."""
    if len(bounds) != len(families) or not len(bounds):
        raise ValueError("Expected one family per opening")
    labels = dict.fromkeys(families)
    index = {label: i for i, label in enumerate(labels)}
    ids = np.array([index[k] for k in families])
    sizes = np.bincount(ids)
    totals = np.zeros((len(sizes), 2))
    np.add.at(totals, ids, bounds)
    rng = np.random.default_rng(SEED)
    samples = np.empty((DRAWS, 2))
    for i in range(0, DRAWS, 500):
        rows = samples[i:i + 500]
        ix = rng.integers(len(sizes), size=(len(rows), len(sizes)))
        rows[:] = totals[ix].sum(axis=1) / sizes[ix].sum(axis=1, keepdims=True)
    return dict(families=len(sizes), largest=int(sizes.max()),
                paired_bootstrap_95pct=[float(np.quantile(samples[:, j], q))
                                        for j, q in enumerate((.025, .975))])


def summarize(runs, *, families=None):
    """Average colors and seeds before sampling families. Bound each unfinished score by 0 and 1."""
    reasons, counts = Counter(), Counter()
    rows = []
    for games in runs:
        scores = []
        for game in games:
            white = game["candidate_white"]
            point = {"1-0": int(white), "0-1": int(not white), "1/2-1/2": .5, "*": None}[game["result"]]
            scores.append([0, 1] if point is None else [point, point])
            counts[point] += 1
            reasons[game["reason"]] += 1
        rows.append(np.array(scores).reshape(-1, 2, 2).mean(axis=1))
    bounds = np.mean(rows, axis=0)
    low, high = bounds.mean(axis=0).tolist()
    n = len(bounds)
    rng = np.random.default_rng(SEED)
    samples = np.empty((DRAWS, 2))
    for i in range(0, DRAWS, 500):
        ix = rng.integers(n, size=(500, n))
        samples[i:i + 500] = bounds[ix].mean(axis=1)
    interval = [float(np.quantile(samples[:, j], q)) for j, q in enumerate((.025, .975))]
    extra = {} if families is None else dict(grouped=grouped_interval(bounds, families))
    return dict(runs=len(runs), opening_families=n, games=counts.total(), **extra,
                wins=counts[1], draws=counts[.5], losses=counts[0], incomplete=counts[None],
                reasons=dict(reasons), score=None if counts[None] else low,
                observed_score_bounds=[low, high], paired_bootstrap_95pct=interval,
                bootstrap_seed=SEED, bootstrap_replicates=DRAWS,
                method="Resample whole openings after averaging colors and seeds. Bounds include "
                       "every possible capped result. Conditional on these checkpoints.")


def blocks(out, lines, manifest, players=None):
    """Read or generate blocks. Bind each one to the exact matchup and book."""
    signature = digest(out / "manifest.json")
    engine = manifest["opponent"].get("inference") == "stockfish"
    games, hashes = [], {}
    for start in range(0, len(lines), BLOCK):
        path = out / f"block-{start:06}.json"
        chunk = lines[start:start + BLOCK]
        if players and not path.exists():
            rows = arena.play(players, chunk, cap=manifest["cap"])
            for row in rows:
                row["opening"] += start
            replay(rows, chunk, manifest["cap"], start, engine_opponent=engine)
            save(path, dict(manifest_sha256=signature, games=rows))
            print(f"Verified {start + len(chunk)}/{len(lines)} openings", flush=True)
        else:
            data = read(path)
            if data["manifest_sha256"] != signature:
                raise ValueError(f"Wrong inputs for {path.name}")
            rows = data["games"]
            replay(rows, chunk, manifest["cap"], start, engine_opponent=engine)
        games.extend(rows)
        hashes[path.name] = digest(path)
    result = dict(**manifest, manifest_sha256=signature, blocks_sha256=hashes, **summarize([games]))
    if players:
        save(out / "summary.json", result)
    elif result != read(out / "summary.json"):
        raise ValueError(f"Summary does not match verified blocks in {out}")
    return games, result


def _play(candidate, second, opponent, openings, out, cap, rules):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    if cap < 1:
        raise ValueError("Expected a positive ply cap")
    lines = book(openings)
    first, a = load(candidate)
    manifest = dict(candidate=a, opponent=opponent, openings_sha256=digest(openings), cap=cap,
                    device="cpu", mlx=mx.__version__, python_chess=chess.__version__, block_size=BLOCK,
                    rules=rules)
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "manifest.json").exists() and any(out.iterdir()):
        raise ValueError("Choose an empty directory or an existing match")
    save(out / "manifest.json", manifest)
    _, report = blocks(out, lines, manifest, (first, second))
    return report


def run(candidate, opponent, openings, out, cap=320):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    second, info = load(opponent)
    return _play(candidate, second, info, openings, out, cap,
                 "Greedy first maximum, queen promotions, immediate draw claims, no search")


def stockfish(candidate, engine, openings, out, *, nodes, cap=320, check=lambda: None):
    """Use a separate, cold search for each decision, even across interleaved games."""
    import chess.engine
    if type(nodes) is not int or nodes < 1:
        raise ValueError("Expected a positive integer node budget")
    check()
    binary = digest(engine)
    options = {"Threads": 1, "Hash": 1, "SyzygyProbeLimit": 0,
               "Skill Level": 20, "UCI_LimitStrength": False}
    with chess.engine.SimpleEngine.popen_uci(str(engine.resolve())) as player:
        if not player.id["name"].startswith("Stockfish "):
            raise ValueError("Expected Stockfish")
        player.configure(options)
        info = dict(inference="stockfish", name=player.id["name"], binary_sha256=binary,
                    nodes=nodes, options=options, new_game_per_move=True,
                    eval_file=player.options["EvalFile"].default)

        def choose(boards):
            check()
            return [player.play(board, chess.engine.Limit(nodes=nodes), game=object()).move
                    for board in boards]

        return _play(candidate, choose, info, openings, out, cap,
                     "Greedy neural player with queen promotions, unrestricted Stockfish opponent, "
                     "immediate draw claims")


def aggregate(folders, openings, out, *, group_plies=None):
    """Pool complete runs for distinct candidates against a fixed or seed-matched opponent."""
    lines = book(openings)
    reports, runs = [], []
    for path in folders:
        manifest = read(path / "manifest.json")
        if manifest["openings_sha256"] != digest(openings):
            raise ValueError("Different opening book")
        games, result = blocks(path, lines, manifest)
        reports.append(result)
        runs.append(games)
    for seat in ("candidate", "opponent"):
        players = [r[seat] for r in reports]
        if seat == "opponent" and any(p.get("inference") == "stockfish" for p in players):
            if any(p != players[0] for p in players):
                raise ValueError("Different Stockfish opponents or budgets")
            continue
        ids = {p["weights_sha256"] for p in players}
        if seat == "opponent" and len(ids) == 1:
            continue
        if len(ids) != len(players):
            raise ValueError(f"Repeated {seat} weights")
        seeds = [p.get("seed") for p in players]
        if any(s is not None for s in seeds) and (None in seeds or len(set(seeds)) != len(players)):
            raise ValueError(f"Inconsistent {seat} seeds")
        if seat == "opponent" and seeds != [r["candidate"].get("seed") for r in reports]:
            raise ValueError("Opponent seeds must match candidate seeds")
        for field in ("inference", "size", "variant", "passes", "params", "seen", "positions",
                      "blend", "batch", "steps", "teacher_adjustment", "auxiliary", "auxiliary_weight",
                      "arm", "forecast_sha256", "teacher_export", "labels_sha256"):
            if len({p.get(field) for p in players}) != 1:
                raise ValueError(f"Different {seat} {field}")
    for field in ("cap", "device", "mlx", "python_chess", "rules", "block_size"):
        if len({r[field] for r in reports}) != 1:
            raise ValueError(f"Different match {field}")
    families = None
    if group_plies is not None:
        if group_plies < 1 or any(len(line) < group_plies for line in lines):
            raise ValueError("Each opening must include the requested prefix")
        families = [_opening(dict(line=line, opening_plies=group_plies)) for line in lines]
    result = dict(**summarize(runs, families=families), openings_sha256=digest(openings), cap=reports[0]["cap"],
                  by_run=[dict(summary_sha256=digest(p / "summary.json"), **r)
                          for p, r in zip(folders, reports, strict=True)])
    if families is not None:
        result["grouped"]["plies"] = group_plies
    out.mkdir(parents=True, exist_ok=True)
    save(out / "summary.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--candidate", type=Path)
    group.add_argument("--aggregate", nargs="+", type=Path, metavar="RUN")
    rival = parser.add_mutually_exclusive_group()
    rival.add_argument("--opponent", type=Path)
    rival.add_argument("--stockfish", type=Path)
    parser.add_argument("--nodes", type=int, help="Stockfish node budget per move")
    parser.add_argument("--openings", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cap", type=int, help="Plies after each opening, default 320")
    parser.add_argument("--group-plies", type=int, help="Also resample shared opening prefixes on aggregation")
    args = parser.parse_args(argv)
    if args.aggregate:
        if args.opponent or args.stockfish or args.nodes is not None or args.cap is not None:
            parser.error("Aggregation reads opponents and caps from the runs")
        result = aggregate(args.aggregate, args.openings, args.out, group_plies=args.group_plies)
    else:
        if args.group_plies is not None:
            parser.error("--group-plies requires --aggregate")
        cap = args.cap if args.cap is not None else 320
        if args.stockfish and args.nodes and args.nodes > 0:
            result = stockfish(args.candidate, args.stockfish, args.openings, args.out,
                               nodes=args.nodes, cap=cap)
        elif args.opponent and args.nodes is None:
            result = run(args.candidate, args.opponent, args.openings, args.out, cap)
        else:
            parser.error("Supply --opponent or --stockfish with a positive --nodes")
    print(json.dumps({k: v for k, v in result.items() if k not in ("by_run", "blocks_sha256")}, indent=2))


if __name__ == "__main__":
    main()
