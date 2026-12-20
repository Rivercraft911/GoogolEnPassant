"""Reserve V64 opening families and independent guardrails. No match or model code is run."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import random
import tempfile

import chess
import chess.engine
import chess.syzygy
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_sprint import MANIFEST, keys
from benchmarks.data.rev2_suites import LIMITS, NODES, STOCKFISH, evaluate, key_at
from benchmarks.data.v64_holdout_openings import (CONTINUATION_NODES, COUNT, ENGINE, SCALE, SEED,
                                                   SUITE_NAMES, complete, generate, guard,
                                                   inventory, qualifies, valid)
from benchmarks.data.v64_holdout_panels import (ENDINGS, PUZZLES, STRATA, TABLES, eligible, endings,
                                                fresh_rows, game_id, puzzle_path, puzzle_stratum,
                                                puzzles, verify_tables)
from benchmarks.data.v64_holdout_scan import (FILES, audit, candidates, expand, screen, signature,
                                             unpack)
from benchmarks.evaluation.rev2_matches import book, digest, read, save

FILES_TO_SEAL = [f"{name}.json" for name in SUITE_NAMES] + [
    "puzzles.json", "mate-options.json", "endgames.json", "families.json", "placements.bin",
]


def choose_openings(pool, accept, count=COUNT):
    """Take one line per family, splitting remaining slots over the remaining suites."""
    rng = random.Random(SEED)
    occupied, used, result = set(), set(), {}
    for j, name in enumerate(SUITE_NAMES):
        left = len(SUITE_NAMES) - j
        target = (count * len(SUITE_NAMES) - len(used) + left - 1) // left
        rows = [(row, *keys(row["line"])) for row in pool if row["suite"] == name]
        rng.shuffle(rows)
        # For theory, prefer a longer named prefix. Within that tier prefer
        # ten-ply branches with no training contact.
        rows.sort(key=lambda x: (-x[0]["named_plies"], x[0]["ten_hit"]))
        chosen = []
        for row, family, branch, root in rows:
            if len(chosen) == target:
                break
            if family in used or branch in occupied or root in occupied or not accept(row["index"]):
                continue
            used.add(family)
            chosen.append(row)
            occupied.update((branch, root))
        minimum = (2*count + 2)//3 if name == "realistic" else count
        if len(chosen) < minimum or (left == 1 and len(chosen) != target):
            raise ValueError(f"Only {len(chosen)} fresh starts for {name}")
        rng.shuffle(chosen)
        result[name] = chosen
    return result


def mates(board):
    """All supported moves mating immediately at this solver turn."""
    answers = []
    for move in list(board.legal_moves):
        if board.gives_check(move):
            board.push(move)
            if board.is_checkmate():
                answers.append(move.uci())
            board.pop()
    return sorted(answers)


def puzzle_options(row):
    path = puzzle_path(row)
    if path is None:
        raise ValueError("Invalid solver line")
    # An earlier mate would make the remaining solution irrelevant.
    for b in path[1:-2:2]:
        if mates(b):
            return None
    replies = mates(path[-2])
    if replies and row["Moves"].split()[-1] not in replies:
        return None
    return replies


def choose_panels(work, tactics, late, accept):
    used_ids, games, counts = set(), set(), Counter()
    chosen, options = [], []
    for i, row in enumerate(tactics):
        if i % 256 == 0:
            guard(work)
        entry = row["original"]
        group = puzzle_stratum(entry)
        pid, game = entry["PuzzleId"], game_id(entry)
        if counts[group] >= PUZZLES[group[0]] or pid in used_ids or game in games:
            continue
        replies = puzzle_options(entry)
        if replies is None or not accept(i):
            continue
        chosen.append(row)
        used_ids.add(pid)
        games.add(game)
        counts[group] += 1
        if len(replies) > 1:
            options.append(dict(id=pid, solver_turn=len(entry["Moves"].split()) // 2, mates=replies))
    if counts != {(i, color): n for i, n in enumerate(PUZZLES) for color in ("white", "black")}:
        raise ValueError(f"Missing puzzle quota {counts}")
    kept, groups = [], Counter()
    for i, row in enumerate(late):
        group = (row["kind"], row["wdl"])
        if groups[group] < ENDINGS and accept(len(tactics) + i):
            groups[group] += 1
            kept.append(row)
    if groups != {(kind, tag): ENDINGS for tag, kinds in STRATA.items() for kind in kinds}:
        raise ValueError(f"Missing ending quota {groups}")
    return chosen, options, kept


def held_mask(out, packed):
    """Publish only sorted, raw SHA-256 digests of canonical 64-byte placements."""
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        raw = Path(tmp) / "placements.bin"
        target = out / raw.name
        values = np.frombuffer(b"".join(packed), "V32")
        hashes = []
        for i in range(0, len(values), 8192):
            guard(out.parents[1])
            x = unpack(values[i:i+8192])
            hashes.append(np.fromiter((hashlib.sha256(row).digest() for row in x), "V32"))
        np.sort(np.concatenate(hashes)).tofile(raw)
        if target.exists():
            check(target, digest(raw))
        else:
            target.hardlink_to(raw)


def select(work, out):
    report = read(out / "screen.json")
    if (report["inputs"] != {p: digest(out / p) for p in FILES} or report["selection"] != SCALE
            or report["manifest"] != MANIFEST or report["historic"]["rows"] != 10_000_000
            or report["scale"]["rows"] != 180_000_000):
        raise ValueError("Different training or evaluation data")
    with np.load(out / "expanded.npz", allow_pickle=False) as raw:
        packed, offsets = raw["keys"], raw["offsets"]
    if signature(packed, offsets) != report["fingerprints"]:
        raise ValueError("Changed neighborhood cache")
    openings, tactics, late = candidates(out)
    flags = report["scale"]["cumulative"]
    blocked = flags["openings"] + flags["puzzles"] + flags["endings"]
    if (len(blocked) != len(openings) + len(tactics) + len(late)
            or len(offsets) != len(blocked) + len(openings) + 1):
        raise ValueError("Case count does not match scan")
    used = set()

    def accept(i):
        if blocked[i]:
            return False
        group = set(packed[offsets[i]:offsets[i+1]].tolist())
        if used.intersection(group):
            return False
        used.update(group)
        return True

    plans = read(out / "prefixes.json")
    origin = {entry["origin"]: i for i, entry in enumerate(openings)}
    grades = []
    for row in read(out / "graded.json"):
        i = origin[row["origin"]]
        if not qualifies(row) or any(row[k] != value for k, value in openings[i].items()):
            raise ValueError("Unrelated opening grade")
        n = len(plans[row["origin"]]["prefix"]) if row["suite"] == "realistic" else 0
        if not blocked[i]:
            grades.append(dict(row, index=i, named_plies=n, ten_hit=flags["ten_ply"][i]))
    suites = choose_openings(grades, accept)
    selected, options, positions = choose_panels(work, tactics, late, lambda i: accept(i+len(openings)))
    held_mask(out, used)
    return suites, selected, options, positions


def freeze(work, out):
    guard(work)
    suites, selected, options, positions = select(work, out)
    info = {}
    for name, rows in suites.items():
        path = out / f"{name}.json"
        save(path, [r["line"] for r in rows])
        starts = book(path)
        groups = Counter(key_at(line, 4) for line in starts)
        scores = [abs(r["scores"][-1]["cp"]) for r in rows]
        info[name] = dict(starts=len(starts), families=len(groups), largest=max(groups.values()),
                          plies=[min(map(len, starts)), max(map(len, starts))],
                          ten_ply_contacts=sum(r["ten_hit"] for r in rows),
                          median_cp=float(np.median(scores)), max_cp=max(scores))
    save(out / "puzzles.json", selected)
    save(out / "mate-options.json", options)
    save(out / "endgames.json", [r["fen"] for r in positions])
    identity = {p: digest(out / p) for p in FILES_TO_SEAL}
    result = dict(selection=SCALE, historic=MANIFEST, seed=SEED, chess=chess.__version__,
                  screen=digest(out / "screen.json"), grades=digest(out / "graded.json"),
                  prefixes=digest(out / "prefixes.json"), files=identity, suites=info,
                  engine=STOCKFISH, nodes=list(NODES), continuation=CONTINUATION_NODES, limits=LIMITS,
                  tables=TABLES, materials={str(k): list(v) for k, v in STRATA.items()},
                  named_plies=dict(sorted(Counter(str(r["named_plies"]) for r in suites["realistic"]).items())),
                  puzzles=len(selected), lines_by_band=[2*n for n in PUZZLES],
                  decisions=sum(len(r["original"]["Moves"].split())//2 for r in selected),
                  multiple_mates=len(options), endgames=len(positions), protected=(out / "placements.bin").stat().st_size//32)
    save(out / "manifest.json", result)
    print("Sealed V64 holdout", digest(out / "manifest.json"), flush=True)
    return suites, selected, positions


def validate_selected(work, out, suites, selected, positions):
    """Replay the published histories from the input sources, with cold engine searches."""
    plans, held = inventory(work, out)
    with chess.engine.SimpleEngine.popen_uci(str(check(work / ENGINE, STOCKFISH))) as player:
        player.configure({"Threads": 1, "Hash": 16})
        for rows in suites.values():
            for row in rows:
                guard(work)
                i = row["origin"]
                line = row["line"]
                if (not valid(line, held) or complete(player, plans[i], i) != line
                        or evaluate(player, line) != row["scores"] or not qualifies(row)):
                    raise ValueError("Opening provenance or scores failed to reproduce")
    available = dict(fresh_rows(work))
    if any(available.get(r["row"]) != r["original"] for r in selected):
        raise ValueError("Puzzle outside the eligible source")
    with chess.syzygy.open_tablebase(str(verify_tables(work)), load_dtz=False) as tb:
        for row in positions:
            guard(work)
            board = chess.Board(row["fen"])
            if (chess.syzygy.normalize_tablename(chess.syzygy.calc_key(board)) != row["kind"]
                    or not eligible(board, tb, row["wdl"])):
                raise ValueError("Invalid ending material or grade")


def verify(work, out, manifest):
    spec = read(check(out / "manifest.json", manifest))
    for name in FILES_TO_SEAL:
        check(out / name, spec["files"][name])
    suites, selected, positions = freeze(work, out)
    validate_selected(work, out, suites, selected, positions)
    rows = [dict(line=line) for name in SUITE_NAMES for line in book(out / f"{name}.json")]
    cases = [rows, read(out / "puzzles.json"), [dict(fen=fen) for fen in read(out / "endgames.json")]]
    expanded = expand(work, cases)
    keys, offsets, sections = expanded
    used = set()
    for i in range(sections["ten_ply"].start):
        group = set(keys[offsets[i]:offsets[i+1]].tolist())
        if used & group:
            raise ValueError("Two evaluation cases share a placement")
        used.update(group)
    held_mask(out, used)
    result = audit(work, out, expanded, verify=True)
    receipt = dict(manifest=manifest, scanner=result["scanner"], placements=result["placements"],
                   historic_rows=result["historic"]["rows"], scale_rows=result["scale"]["rows"],
                   contacts=result["historic"]["contacts"] + result["scale"]["contacts"],
                   repeated_opening_grades=len(rows)*len(NODES), repeated_endings=len(positions),
                   checked_puzzles=len(selected))
    save(out / "verified.json", receipt)
    print("Verified V64 holdout", digest(out / "verified.json"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("stage", choices=("families", "build", "verify"))
    parser.add_argument("--manifest", help="Required for verify only")
    args = parser.parse_args()
    if (args.stage == "verify") != bool(args.manifest):
        parser.error("Pin the manifest only for verification")
    work = args.work.resolve()
    guard(work)
    out = work / "v64/holdout"
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "families":
        inventory(work, out)
        return
    # The historical scanner imports the MLX match module. Use CPU throughout.
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    if args.stage == "verify":
        verify(work, out, args.manifest)
        return
    save(out / "graded.json", generate(work, out))
    save(out / "endgame-candidates.json", endings(work))
    save(out / "puzzle-candidates.json", puzzles(work))
    screen(work, out)
    freeze(work, out)


if __name__ == "__main__":
    main()
