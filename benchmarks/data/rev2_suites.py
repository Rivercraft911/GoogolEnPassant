"""Freeze three supplemental match suites using opening names and offline evaluations.

Supply the five CC0 TSV files from lichess-org/chess-openings at SOURCE_REVISION.
Training and match players never see the engine scores. The runner consumes UCI
history arrays only. Scoring resumes from complete blocks in the output folder.
"""

import argparse
from collections import Counter
import csv
import random
from pathlib import Path

import chess
import chess.engine
import numpy as np

from benchmarks.data.game_split import _placement
from benchmarks.data.rev2_cache import blocked, check
from benchmarks.data.rev2_openings import candidates, placement, previous, replay, training_hits
from benchmarks.evaluation.rev2_matches import book, digest, read, save


SOURCE_REVISION = "48a8c0e733facfdc9a3723fe882e51ec28014074"
SOURCES = {
    "a.tsv": "3282e4c9155289a29224f9a85fba0decb46efa35c2fa5e39662d2ac48fb0f793",
    "b.tsv": "2744a3890879bd9dce79093147fe5b6c3a9d9d42a3388af698e67b6829be1c48",
    "c.tsv": "447bbd4b15d68067b150faf12bf66aa14b18582cf80d736aaa7c0081131806ef",
    "d.tsv": "1cf4057a8aece94f27bb3f278ad410ee2844831a642364eeceaafa091dbcceda",
    "e.tsv": "48c6f6645b031a5937c8386839debab0e2e48837251687ba1afb6369677f8546",
}
PRIMARY = "f3eaf384c458099b4b7867306f28bac12d012c0000d5e173bf0f1eb9967fa915"
STOCKFISH = "8eed61129d1493c5d1f2fd9323f0c54c47ac49319911fbde18c6b9c87e8b13c5"
SEED = 620244
NODES = (16_384, 131_072)
LIMITS = dict(balanced=25, realistic=125, chaotic=150)
COUNT = 128


def named(rows, prefixes):
    """Retain exact lines, including odd lengths. Collect even short known prefixes."""
    for row in rows:
        board = chess.Board()
        for token in row["pgn"].split():
            if token.endswith("."):
                continue
            if not board.push_san(token) or board.outcome(claim_draw=True):
                break
            if board.ply() == 4:
                prefixes.add(placement(board))
        else:
            if 10 <= board.ply() <= 26:
                yield placement(board), dict(eco=row["eco"], name=row["name"],
                                             line=[m.uci() for m in board.move_stack])


def pool(work, source):
    prefixes, roots, _ = previous(work)
    original = work / "v61/openings"
    manifest = read(check(original / "manifest.json", PRIMARY))
    for key, split in manifest["splits"].items():
        for line in read(check(original / f"{key}.json", split["sha256"])):
            prefix, x = replay(line)
            prefixes.add(prefix)
            roots.add(_placement(x))
    roots.update(blocked(work))
    lines = {}
    for name, stamp in SOURCES.items():
        with check(source / name, stamp).open(encoding="utf-8") as handle:
            for key, item in named(csv.DictReader(handle, delimiter="\t"), prefixes):
                if key not in roots:
                    lines.setdefault(key, item)
    random_lines = candidates(np.random.default_rng(SEED), None, prefixes, roots | lines.keys(),
                              Counter(), count=512)
    lines.update({k: dict(eco=None, name=None, line=v) for k, v in random_lines.items()})
    overlaps = training_hits(work, set(lines))
    return [item for key, item in lines.items() if key not in overlaps], len(overlaps)


def evaluate(engine, line):
    """Read the last unbounded PV score from White's perspective at each budget."""
    board = chess.Board()
    for move in line:
        board.push_uci(move)
    scores = []
    for budget in NODES:
        last = None
        with engine.analysis(board, chess.engine.Limit(nodes=budget), game=object()) as search:
            for info in search:
                if (info.get("pv") and "score" in info and not info.get("upperbound")
                        and not info.get("lowerbound")):
                    last = info
        if last is None or last["nodes"] <= 0:
            raise ValueError("No evaluation for starting position")
        scores.append(dict(cp=last["score"].white().score(), depth=last["depth"], nodes=last["nodes"]))
    return scores


def score_pool(engine, lines, out, guard):
    """Bind every block to the exact ordered histories and fixed engine settings."""
    spec = dict(python_chess=chess.__version__, revision=SOURCE_REVISION, engine=STOCKFISH,
                budgets=list(NODES), threads=1, hash_mib=16, seed=SEED, lines=lines)
    marker = out / "inputs.json"
    save(marker, spec)
    signature = digest(marker)
    scores = []
    with chess.engine.SimpleEngine.popen_uci(str(check(engine, STOCKFISH))) as player:
        if "Stockfish 19" not in player.id["name"]:
            raise ValueError("Unexpected engine version")
        player.configure({"Threads": 1, "Hash": 16})
        for start in range(0, len(lines), 32):
            guard()
            file = out / f"block-{start:05d}.json"
            group = lines[start:start + 32]
            if not file.exists():
                values = [evaluate(player, item["line"]) for item in group]
                save(file, dict(inputs=signature, start=start, scores=values))
            data = read(file)
            if data["inputs"] != signature or data["start"] != start or len(data["scores"]) != len(group):
                raise ValueError("Wrong evaluation block")
            scores.extend(data["scores"])
            print("Evaluated", len(scores), "/", len(lines), flush=True)
    return [dict(item, scores=s) for item, s in zip(lines, scores, strict=True)]


def eligible(row, suite):
    return ((row["eco"] is None) == (suite == "chaotic") and len(row["scores"]) == len(NODES)
            and all(type(r["cp"]) is int and abs(r["cp"]) <= LIMITS[suite] for r in row["scores"]))


def key_at(line, n):
    board = chess.Board()
    if len(line) < n:
        raise ValueError("Short line")
    for move in line[:n]:
        board.push_uci(move)
    return placement(board)


def select(rows, *, count=COUNT):
    """Allocate the narrowest filter first. Spread named starts over ECO volumes and families."""
    rng = random.Random(SEED)
    roots, branches = set(), set()
    picks = {}
    keys = []
    for row in rows:
        line = row["line"]
        prefix, x = replay(line)
        n = 8 if row["eco"] is None else 10
        keys.append((prefix, key_at(line, n), _placement(x)))
    for suite in LIMITS:
        available = [i for i, item in enumerate(rows) if eligible(item, suite)]
        rng.shuffle(available)
        volume, family, codes = Counter(), Counter(), Counter()
        picks[suite] = []

        def priority(i):
            code = rows[i]["eco"] or "-"
            return volume[code[0]], family[keys[i][0]], codes[code]

        for _ in range(count):
            available = [i for i in available if keys[i][1] not in branches and keys[i][2] not in roots]
            if not available:
                raise ValueError(f"Too few distinct {suite} starts for {count} pairs")
            i = min(available, key=priority)
            prefix, branch, root = keys[i]
            roots.add(root)
            branches.add(branch)
            code = rows[i]["eco"] or "-"
            volume[code[0]] += 1
            family[prefix] += 1
            codes[code] += 1
            picks[suite].append(rows[i])
    return picks


def build(work, source, engine, out, stop):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)

    def guard():
        if any(p.exists() for p in stop):
            raise SystemExit("Stop requested")

    guard()
    out.mkdir(parents=True, exist_ok=True)
    lines, overlaps = pool(work, source)
    print("Candidates", len(lines), "training exclusions", overlaps, flush=True)
    rows = score_pool(engine, lines, out, guard)
    chosen = select(rows)
    result = dict(inputs=digest(out / "inputs.json"), primary=PRIMARY, training_exclusions=overlaps,
                  engine=STOCKFISH, sources=SOURCES, revision=SOURCE_REVISION, seed=SEED,
                  budgets=list(NODES), candidates=len(rows), suites={})
    for name, subset in chosen.items():
        details = out / f"{name}-details.json"
        path = out / f"{name}.json"
        save(details, subset)
        save(path, [r["line"] for r in subset])
        starts = book(path)
        groups = Counter(key_at(line, 4) for line in starts)
        cp = [abs(item["scores"][-1]["cp"]) for item in subset]
        result["suites"][name] = dict(sha256=digest(path), details=digest(details), count=len(starts),
            qualifying=sum(eligible(r, name) for r in rows), limit_cp=LIMITS[name],
            families=len(groups), largest_family=max(groups.values()),
            median_abs_cp=float(np.median(cp)), max_abs_cp=max(cp),
            eco_volumes=dict(Counter((item["eco"] or "-")[0] for item in subset)))
        print(name, result["suites"][name], flush=True)
    save(out / "manifest.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "source", "engine", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--stop", action="append", default=[], type=Path)
    build(**vars(parser.parse_args()))
