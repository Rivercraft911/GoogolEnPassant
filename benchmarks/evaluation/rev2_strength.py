"""Estimate strength on a local, timed Stockfish scale with paired openings. No human rating."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import chess
import chess.engine
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_matches as matches
from benchmarks.evaluation.rev2_league import RIVALS
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import rev2_gate as gate, rev2_secondary as secondary
from benchmarks.selfplay.trajectory_arena import play
from benchmarks.training.rev2_question import RELEASES

LEVELS = (1600, 1900, 2200)
SEED = 624100
PER_SUITE = 32
CHUNK = 8
CAP = 400
MS = 50
HOLY = "f84639d65ef77900d9579e608294ee7076a4cabb1c5b56e41e3bfba8061c0b43"
OPTIONS = {"Threads": 1, "Hash": 16, "SyzygyProbeLimit": 0, "UCI_LimitStrength": True}


def sample(books):
    """Choose families before lines. Give the smallest suite first choice of shared families."""
    rng = np.random.default_rng(SEED)
    seen, rows = set(), []
    for name in ("balanced", "realistic", "chaotic"):
        _, lines, families = books[name]
        group = {}
        for i, family in enumerate(families):
            if family not in seen:
                group.setdefault(family, []).append(i)
        keys = sorted(group)
        if len(keys) < PER_SUITE:
            raise ValueError("Too few distinct four-ply families")
        for j in rng.permutation(len(keys))[:PER_SUITE]:
            family = keys[j]
            seen.add(family)
            i = int(rng.choice(group[family]))
            rows.append(dict(suite=name, index=i, slot=len(rows) % 3, line=lines[i]))
    return rows


def rating(points):
    """Invert the mean expected score for an equal number of games against each setting."""
    p = np.asarray(points, dtype=np.float64)
    if not np.isfinite(p).all() or (p <= 0).any() or (p >= 1).any():
        raise ValueError("An interior score is required for a finite rating")
    # Shifting the log odds by the weakest and strongest opponent brackets the solution.
    x = 400 * np.log10(p / (1 - p))
    lo, hi = x + min(LEVELS), x + max(LEVELS)
    for _ in range(32):
        mid = (lo + hi) / 2
        expected = sum(1 / (1 + 10 ** ((level - mid) / 400)) for level in LEVELS) / len(LEVELS)
        lo, hi = np.where(expected < p, mid, lo), np.where(expected < p, hi, mid)
    return (lo + hi) / 2


def estimates(groups, starts):
    """Keep all levels, models and colors together when resampling each opening."""
    names = list(groups)
    scores = np.stack([groups[k] for k in names])
    if (scores.shape != (len(names), len(LEVELS), len(starts), 2) or not np.isfinite(scores).all()
            or (scores < 0).any() or (scores > 1).any() or (scores[..., 0] > scores[..., 1]).any()):
        raise ValueError("Missing or invalid score bounds")
    per_start = scores.mean(axis=1).transpose(1, 0, 2)
    rng = np.random.default_rng(SEED + 1)
    labels = np.array([row["suite"] for row in starts])
    subsets = [np.flatnonzero(labels == k) for k in sorted(set(labels))]
    draws = np.empty((20_000, len(names), 2))
    for i in range(0, len(draws), 256):
        block = draws[i:i + 256]
        ix = np.concatenate([rng.choice(ids, (len(block), len(ids))) for ids in subsets], axis=1)
        block[:] = per_start[ix].mean(axis=1)
    fitted, samples = rating(per_start.mean(axis=0)), rating(draws)
    anchor = names.index("pawn")
    result = {}
    for i, name in enumerate(names):
        def interval(x):
            return [float(np.quantile(x[:, 0], .025)), float(np.quantile(x[:, 1], .975))]

        delta = fitted[i] - fitted[anchor, ::-1]
        differences = samples[:, i] - samples[:, anchor, ::-1]
        result[name] = dict(bounds=fitted[i].tolist(), ci95=interval(samples[:, i]))
        if name != "pawn":
            result[name].update(minus_pawn=delta.tolist(), minus_pawn_ci95=interval(differences))
    return result


def roster(work, spec, stamp):
    """Require the actual independently graded checkpoints and published references."""
    import mlx.core as mx
    players, reports = {}, {}

    def register(name, path, sha, expected=None):
        player, info = matches.load(check(path, sha))
        if expected and info != expected:
            raise ValueError(f"Unexpected player {name}")
        players.setdefault(name, []).append((player, info))

    for size in ("book", "blunder"):
        path = work / f"v63/confirmation/report-{size}/report.json"
        reports[size] = digest(path)
        group = secondary.identities(spec, stamp, read(path), size)["candidate"]
        for entry in group:
            folder = work / "v61/runs/confirm" / f"{size}-candidate-{entry['seed']}"
            register(size, folder/"model.safetensors", entry["weights_sha256"], entry)
    for name in ("pawn", "l1"):
        path, sha = RIVALS[name]
        register(name, work/path, sha)
    for name, sha in dict(**RELEASES, holyhell=HOLY).items():
        register("v1-" + name, work.parent/f"releases/v1.0.0/{name}.safetensors", sha)
    mx.clear_cache()
    return players, reports


def jobs(starts, players):
    rng = np.random.default_rng(SEED + 2)
    chunks = []
    for slot in range(3):
        ids = [i for i, x in enumerate(starts) if x["slot"] == slot]
        rng.shuffle(ids)
        chunks.extend(ids[i:i + CHUNK] for i in range(0, len(ids), CHUNK))
    rng.shuffle(chunks)
    for block, ids in enumerate(chunks):
        for level in rng.permutation(LEVELS):
            for name in rng.permutation(sorted(players)):
                yield block, ids, int(level), str(name)


def play_block(engine, level, policy, lines, guard):
    engine.configure({"UCI_Elo": level})
    nodes = []
    started = monotonic()

    def reply(boards):
        result = []
        for board in boards:
            guard()
            move = engine.play(board, chess.engine.Limit(time=MS / 1000), game=object(),
                               info=chess.engine.INFO_BASIC)
            nodes.append(move.info.get("nodes", 0))
            result.append(move.move)
        return result

    games = play((policy, reply), lines, cap=CAP)
    return dict(games=games, moves=len(nodes), nodes=sum(nodes), elapsed_s=monotonic() - started)


def validate(row, identity, lines):
    if row["identity"] != identity:
        raise ValueError("Mismatched match block")
    matches.replay(row["games"], lines, CAP, engine_opponent=True)
    moves = sum((len(r["line"]) - r["opening_plies"]
                 + int((r["opening_plies"] % 2 == 0) != r["candidate_white"])) // 2 for r in row["games"])
    if row["moves"] != moves or row["nodes"] < 0 or not 0 < row["elapsed_s"] < float("inf"):
        raise ValueError("Wrong engine move count or timing")


def process(folder, stamp, players, starts, engine, guard):
    arrays = {k: np.full((len(LEVELS), len(starts), 2), np.nan) for k in players}
    counts, hashes = {name: {str(level): Counter() for level in LEVELS} for name in players}, {}
    for i, (block, ids, level, name) in enumerate(jobs(starts, players), 1):
        guard()
        slot = starts[ids[0]]["slot"] if len(players[name]) > 1 else 0
        policy, info = players[name][slot]
        lines = [starts[j]["line"] for j in ids]
        identity = dict(manifest=stamp, starts=ids, level=level, name=name, weights=info["weights_sha256"])
        path = folder / f"{block:02d}-{level}-{name}.json"
        if engine and not path.exists():
            data = dict(identity=identity, **play_block(engine, level, policy, lines, guard))
            validate(data, identity, lines)
            save(path, data)
        row = read(path)
        validate(row, identity, lines)
        games = row["games"]
        arrays[name][LEVELS.index(level), ids] = secondary.opening_bounds(games)
        totals = counts[name][str(level)]
        totals.update(dict(moves=row["moves"], nodes=row["nodes"], games=len(games),
                           repetitions=sum(r["reason"] == "THREEFOLD_REPETITION" for r in games)))
        for game in games:
            result = game["result"]
            tag = ("incomplete" if result == "*" else "draws" if result == "1/2-1/2"
                   else "wins" if (result == "1-0") == game["candidate_white"] else "losses")
            totals[tag] += 1
        hashes[path.name] = digest(path)
        print(i, name, level, block, round(row["elapsed_s"], 1), flush=True)
    if not engine:
        fitted = estimates(arrays, starts)
        for name, levels in counts.items():
            for j, level in enumerate(LEVELS):
                row = levels[str(level)]
                if row["games"] != 2 * len(starts):
                    raise ValueError("Wrong game count")
                score = (row["wins"] + .5 * row["draws"]) / row["games"]
                bounds = [score, score + row["incomplete"] / row["games"]]
                np.testing.assert_allclose(arrays[name][j].mean(axis=0), bounds, rtol=0, atol=1e-10)
                row["bounds"] = bounds
        save(folder/"report.json", dict(manifest=stamp, blocks=hashes, ratings=fitted, levels=counts,
                                        games=2 * len(starts) * len(LEVELS) * len(players),
                                        bootstrap=20_000, bootstrap_seed=SEED + 1))
        for name, result in fitted.items():
            print(name, result["bounds"], result["ci95"])


def main():
    import mlx.core as mx

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "play", "grade"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--contract", type=Path, required=True)
    p.add_argument("--contract-sha256", required=True)
    p.add_argument("--manifest-sha256")
    args = p.parse_args()
    if (args.stage == "plan") == bool(args.manifest_sha256):
        p.error("Provide the plan digest only for play and grade")
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550 * 2**20)
    work = args.work.resolve()
    folder = work/"v63/strength"
    folder.mkdir(exist_ok=True)

    def guard():
        if any(p.exists() for p in (folder/"STOP", work/"v63/control/STOP", work/"v27/control/STOP")):
            raise SystemExit("Stop requested")

    guard()
    spec = gate.contract_data(args.contract, args.contract_sha256)
    starts = sample(secondary.books(work/"v61", spec))
    players, reports = roster(work, spec, args.contract_sha256)
    sf, sha = RIVALS["stockfish64"]
    binary = check(work/sf, sha)
    manifest = dict(contract=args.contract_sha256, grades=reports, seed=SEED, starts=starts, levels=list(LEVELS),
                    engine=sha, options=OPTIONS, milliseconds=MS, cap=CAP, reset_each_move=True,
                    device="cpu", chunk=CHUNK, mlx=mx.__version__, chess=chess.__version__, numpy=np.__version__,
                    players={k: [info for _, info in v] for k, v in players.items()}, code=digest(Path(__file__)))
    path = folder/"manifest.json"
    if args.stage == "plan":
        save(path, manifest)
        print("Games", 2 * len(starts) * len(LEVELS) * len(players), "manifest", digest(path))
        return
    stamp = args.manifest_sha256
    if read(check(path, stamp)) != manifest:
        raise ValueError("Different players, engine, openings or settings")
    if args.stage == "grade":
        return process(folder, stamp, players, starts, None, guard)
    with chess.engine.SimpleEngine.popen_uci(str(binary)) as player:
        if player.id["name"] != "Stockfish 19":
            raise ValueError("Expected Stockfish 19")
        player.configure(OPTIONS)
        process(folder, stamp, players, starts, player, guard)


if __name__ == "__main__":
    main()
