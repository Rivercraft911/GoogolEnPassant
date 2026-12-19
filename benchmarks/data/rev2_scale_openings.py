"""Prepare fresh realistic, balanced and chaotic starts for comparisons on the 180M selection."""

import argparse
from collections import Counter
import hashlib
import io
from pathlib import Path
import random
import tempfile

import chess
import numpy as np

from benchmarks.data.rev2_bundle import BOOKS, DEVELOPMENT
from benchmarks.data.rev2_cache import BLOCK, blocked, check
from benchmarks.data.rev2_openings import placement, previous
from benchmarks.data.rev2_scale_pool import TARGET, scan, scanner
from benchmarks.data.rev2_scale_read import Selection
from benchmarks.data.rev2_sprint import SCORES, SUITES, keys, source
from benchmarks.data.rev2_suites import LIMITS, NODES, STOCKFISH, eligible, score_pool
from benchmarks.evaluation.rev2_matches import book, digest, read, save
from benchmarks.evaluation.rev2_teacher import PANEL
from gep.board import encode_boards, legal_moves

EXTRA = "38e0b55583809c788ecfaa67a706326de42c97a08947b87ea79b2872aab62706"
PICK = 710219
COUNT = 96
CAP = 8
SUITE_NAMES = ("realistic", "balanced", "chaotic")


def position_after(line, held=None):
    position = chess.Board()
    for move in line:
        if not position.push_uci(move):
            raise ValueError("Null move in opening")
        if held is not None and position.ply() >= 6:
            held.add(placement(position))
    return position


def candidates(work):
    """Only use earlier opening grades and unused lines after the graded part of the policy pool."""
    held = blocked(work)
    _, old, paths = previous(work)
    held.update(old)
    extra = work / "v63/extra"
    record = read(check(extra / "manifest.json", EXTRA))
    sample = read(check(extra / "inputs.json", record["inputs"]))
    if record["counts"]["graded"] != len(record["blocks"]) * 16:
        raise ValueError("Unexpected number of previously evaluated policy samples")
    files = {extra / "book.json": record["sha256"], work / "v61/openings/dev.json": DEVELOPMENT}
    for folder, stamp, section in (("v61/suites", SUITES, "suites"), ("v62/openings", BOOKS, "books")):
        root = work / folder
        for name, item in read(check(root / "manifest.json", stamp))[section].items():
            files[root / (name + ".json")] = item["sha256"]
    for path, sha in files.items():
        for line in book(check(path, sha)):
            position_after(line, held)
    for entry in read(check(work / "v63/panel/panel.json", PANEL))["rows"]:
        held.update(keys(entry["line"])[1:])
    pool = []
    for item in source(work / "v61/suites"):
        name = "chaotic" if item["eco"] is None else "realistic"
        if eligible(item, name):
            pool.append(dict(item, suite=name))
    for line in sample["lines"][record["counts"]["graded"]:]:
        pool.append(dict(suite="balanced", line=line, eco=None, name=None))
    rows = []
    for item in pool:
        line = item["line"]
        end = position_after(line)
        key = placement(end)
        if key in held or end.outcome(claim_draw=True) or end.legal_moves.count() < 2:
            continue
        rows.append(item)
        held.add(key)
    provenance = dict(original=SUITES, scores=SCORES, sprint=BOOKS, extra=EXTRA, panel=PANEL,
                      development=DEVELOPMENT, earlier={str(p): digest(work / p) for p in paths})
    return rows, provenance


def encoded(rows):
    """Use each exact history to compute the first legal decisions, with the usual action set."""
    boards = [position_after(row["line"]) for row in rows]
    x, _, flips = encode_boards(boards)
    m = np.zeros((len(boards), 80, 2), np.uint8)
    counts = np.zeros(len(boards), np.uint8)
    for i, board in enumerate(boards):
        moves = [divmod(index, 64) for index, _ in legal_moves(board, flips[i])]
        if not 2 <= len(moves) <= 80:
            raise ValueError("Invalid root for a game")
        m[i, :len(moves)] = moves
        counts[i] = len(moves)
    return x.astype(np.uint8), m, counts


def intersections(probes, archive, roots, blocks):
    """Find which individual starts have a root or child in common with any training root or child."""
    if probes.nkeys() or archive.nkeys():
        raise ValueError("Expected two empty placement tables")
    scan(probes, *roots, protect=True)
    if archive.nkeys():
        raise ValueError("Shared placement tables")
    n = contacts = 0
    for arrays, mask in blocks:
        n += int(mask.sum())
        flags = scan(probes, *arrays, mask=mask)
        hits = np.flatnonzero(flags > 1)
        if len(hits):
            scan(archive, *(x[hits] for x in arrays), protect=True)
            contacts += len(hits)
    return n, contacts, scan(archive, *roots)


def selected_parts(training, guard):
    """Read each selected source only once. Bind the same mask and source bytes as label generation."""
    seen = 0
    for i, packed in enumerate(training.mask):
        guard()
        mask = np.unpackbits(packed).astype(bool)
        if not np.any(mask):
            continue
        info = training.sources[f"part{i:02d}"]
        data = (training.folder / info["file"]).read_bytes()
        if info["rows"] != BLOCK or hashlib.sha256(data).hexdigest() != info["sha256"]:
            raise ValueError("Changed training source")
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            arrays = tuple(z[k] for k in ("x", "m", "count"))
        del data
        yield arrays, mask
        seen += int(mask.sum())
        if i % 20 == 19:
            print("Scanned", i+1, "sources", seen, "training rows", flush=True)


def screen(work, folder, selection, guard):
    rows, provenance = candidates(work)
    print("Candidates", Counter(item["suite"] for item in rows), flush=True)
    training = Selection(work, work/"v63/scale-pool", selection)
    with tempfile.TemporaryDirectory(dir=folder) as a, tempfile.TemporaryDirectory(dir=folder) as b:
        probes, code = scanner(work, Path(a))
        archive, same = scanner(work, Path(b))
        if code != same:
            raise ValueError("Different placement rules")
        n, contacts, flags = intersections(probes, archive, encoded(rows), selected_parts(training, guard))
    if n != TARGET:
        raise ValueError("Incomplete training overlap check")
    retained = [r for r, f in zip(rows, flags, strict=True) if not f]
    counts = {s: dict(before=sum(r["suite"] == s for r in rows), after=sum(r["suite"] == s for r in retained))
              for s in SUITE_NAMES}
    path = folder / "screen.json"
    save(path, dict(selection=selection, provenance=provenance, scanner=code, rows=n, contacts=contacts,
                    counts=counts, candidates=retained))
    print(counts, digest(path), flush=True)


def qualifies(row):
    scores = row["scores"]
    return (len(scores) == len(NODES)
            and all(type(r["cp"]) is int and abs(r["cp"]) <= LIMITS[row["suite"]] for r in scores))


def choose(rows, count=COUNT, cap=CAP):
    """Spread theory over opening families first. Keep the matches independent of student scores."""
    rng = random.Random(PICK)
    occupied, used = set(), set()
    result = {}
    for name in SUITE_NAMES:
        pool = [(row, *keys(row["line"])) for row in rows if row["suite"] == name and qualifies(row)]
        rng.shuffle(pool)
        families, volumes = Counter(), Counter()
        chosen = []
        while len(chosen) < count:
            pool = [x for x in pool if x[1] not in used and families[x[1]] < cap
                    and x[2] not in occupied and x[3] not in occupied]
            if not pool:
                raise ValueError(f"Only {len(chosen)} eligible {name} openings")
            row, prefix, branch, root = min(pool, key=lambda x: (families[x[1]], volumes[(x[0]["eco"] or "-")[0]]))
            occupied.update((branch, root))
            families[prefix] += 1
            volumes[(row["eco"] or "-")[0]] += 1
            chosen.append(row)
        used.update(families)
        rng.shuffle(chosen)
        result[name] = chosen
    return result


def measurements(group, path):
    families = Counter(keys(row["line"])[0] for row in group)
    scores = [abs(row["scores"][-1]["cp"]) for row in group]
    plies = [len(row["line"]) for row in group]
    return dict(starts=len(group), sha256=digest(path), families=len(families), largest=max(families.values()),
                median_cp=float(np.median(scores)), max_cp=max(scores), plies=[min(plies), max(plies)])


def freeze(work, folder, selection, screen_sha, manifest, guard):
    doc = read(check(folder / "screen.json", screen_sha))
    if (not manifest and doc["selection"] != selection) or doc["rows"] != TARGET:
        raise ValueError("Unrelated overlap scan")
    check(work / "v63/scale-pool/summary.json", doc["selection"])
    marker = folder / "manifest.json"
    if manifest:
        check(marker, manifest)
        report = read(check(work/"v63/scale-holdout/summary.json", selection))
        if report["holdout"] != manifest:
            raise ValueError("Selected archive was built for different openings")
    engine = work / "v18/teacher/stockfish/stockfish-macos-universal"
    # Few theory starts survived the original screen. Freeze first, then exclude training
    # rows near the chosen openings. Using only surviving theory starts would bias the suite.
    rows, provenance = candidates(work)
    if (provenance != doc["provenance"]
            or Counter(r["suite"] for r in rows) != {k: v["before"] for k, v in doc["counts"].items()}):
        raise ValueError("Changed candidate pool")
    balanced = [r for r in rows if r["suite"] == "balanced"]
    grades = folder / "scores"
    grades.mkdir(exist_ok=True)
    policy = score_pool(engine, balanced, grades, guard)
    by_suite = choose([r for r in rows if r["suite"] != "balanced"] + policy)
    reports = {}
    for name, group in by_suite.items():
        path = folder / f"{name}.json"
        lines = [row["line"] for row in group]
        if not manifest:
            save(path, lines)
        if book(path) != lines:
            raise ValueError("Changed opening order")
        reports[name] = measurements(group, path)
    summary = dict(prior_selection=doc["selection"], screen=screen_sha, screened=doc["counts"],
                   provenance=doc["provenance"], prior_contacts=doc["contacts"],
                   training_rows=doc["rows"], scanner=doc["scanner"], code=digest(Path(__file__)),
                   pick=PICK, engine=STOCKFISH, nodes=list(NODES), limits=LIMITS, suites=reports,
                   eligible_balanced=sum(map(qualifies, policy)),
                   scores={p.name: digest(p) for p in sorted(grades.glob("*.json"))})
    save(marker, summary)
    print(reports, digest(marker), flush=True)
    if manifest:
        # Independent engine process and grading directory for every selected score.
        repeat = folder / "repeat"
        repeat.mkdir(exist_ok=True)
        tested = [r for group in by_suite.values() for r in group]
        rescored = score_pool(engine, [{k: v for k, v in r.items() if k != "scores"} for r in tested], repeat, guard)
        if tested != rescored:
            raise ValueError("Different opening grades on second evaluation")
        # Repeat the overlap test in one direction using only the published opening files.
        training = Selection(work, work/"v63/scale-holdout", selection)
        published = [dict(line=line) for name in SUITE_NAMES for line in book(folder/f"{name}.json")]
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            native, code = scanner(work, Path(temp))
            if code != doc["scanner"] or native.nkeys():
                raise ValueError("Different scanner or stale training check")
            scan(native, *encoded(published), protect=True)
            n = 0
            for arrays, mask in selected_parts(training, guard):
                if np.any(scan(native, *arrays, mask=mask) > 1):
                    raise ValueError("Opening overlaps the selected training set")
                n += int(mask.sum())
            if n != TARGET:
                raise ValueError("Incomplete verification")
        save(folder / "verified.json", dict(manifest=manifest, selection=selection, repeated=len(tested)*len(NODES),
                                             training_rows=n, contacts=0,
                                             receipts={p.name: digest(p) for p in sorted(repeat.glob("*.json"))}))
        print("Confirmed", len(tested), "openings against", n, "rows", digest(folder/"verified.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("screen", "freeze", "check"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--selection", required=True, help="Original index for screen/freeze, updated index for check")
    p.add_argument("--screen")
    p.add_argument("--manifest")
    args = p.parse_args()
    folder = args.work / "v63/scale-openings"
    folder.mkdir(parents=True, exist_ok=True)

    def guard():
        if any((path / "STOP").exists() for path in (folder, args.work/"v63/control", args.work/"v27/control")):
            raise SystemExit("Stop requested")

    guard()
    if args.stage == "screen":
        if args.screen or args.manifest:
            p.error("Use only the selection digest when screening")
        screen(args.work, folder, args.selection, guard)
    else:
        if not args.screen or (args.stage == "check") != bool(args.manifest):
            p.error("Need the screen digest to freeze and both digests to verify")
        freeze(args.work, folder, args.selection, args.screen, args.manifest, guard)


if __name__ == "__main__":
    main()
