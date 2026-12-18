"""Freeze the Rev 2 confirmation cases with --prepare, then score one frozen policy."""

import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path
import random

import chess
import chess.syzygy
import numpy as np

from benchmarks.data.game_split import _placement
from benchmarks.evaluation.conversion import evaluate
from benchmarks.evaluation.echo3_endgames import GROUPS
from benchmarks.evaluation.rev2_matches import load, save
from gep.board import encode_fen
from gep.evaluation.puzzles import _decisions


SEED = 610247
STARTS_SHA256 = "7ec1f5a66933475b96c0ec6c3dc3b69ea94111bdbef95671951ab66b7e53e4ec"
SOURCES = {
    "v45/quarantine.jsonl": "26662bc732b025a9b85d2bdabf4132cc7d18829b9653c60a83606f15e9d3a6f6",
    "v45/mate-options.jsonl": "128bbe2b59105fceb3647c1cbbc1c15beacb8026fc187d43f5aa638c1d79360f",
    "v46/diagnostic.jsonl": "5a2d5233e56a8798b894ee1e7b269c37e067da2c4a94cad5f253c3879523c22f",
    "v46/checksums.json": "20d65ae36904b6fa2d42bf05d3b16918b69668efc484cdf22a53995b98f0e182",
    "v60/endgames/starts.json": "988e3d0eafb0451b6ce63d6d8a20498628d726397c1bbb2769adb8ef87de87c4",
    "v60/extra/starts.json": "3ff43ecbee2901a74f276933c61b769f12e46344631f0068b6c17d9bccce9923",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_sources(work):
    for name, sha in SOURCES.items():
        if digest(work / name) != sha:
            raise ValueError(f"Source hash mismatch for {name}")
    for name, sha in json.loads((work / "v46/checksums.json").read_text()).items():
        if digest(work / "v46/tables" / name) != sha:
            raise ValueError(f"Tablebase hash mismatch for {name}")
    rows = [json.loads(line) for line in (work / "v45/quarantine.jsonl").read_text().splitlines()]
    options = {}
    for line in (work / "v45/mate-options.jsonl").read_text().splitlines():
        entry = json.loads(line)
        options[entry["id"], entry["solver_turn"]] = set(entry["mates"])
    return rows, options


def line_placements(rows, options):
    """Cover pre-setup, every reference board, and all alternate mating leaves."""
    for row in rows:
        source = row["original"]
        board = chess.Board(source["FEN"])
        yield encode_fen(board.fen())[0]
        for ply, uci in enumerate(source["Moves"].split()):
            if ply % 2:
                for mate in sorted(options.get((source["PuzzleId"], (ply + 1) // 2), set()) - {uci}):
                    board.push_uci(mate)
                    if not board.is_checkmate():
                        raise ValueError("Invalid alternate mate")
                    yield encode_fen(board.fen())[0]
                    board.pop()
            board.push_uci(uci)
            yield encode_fen(board.fen())[0]


def select_starts(rows, blocked, tablebase, *, per_group=512):
    seen = {_placement(x) for x in blocked}
    pools = {key: [] for key in GROUPS}
    for row in rows:
        fen = row["fen"]
        key = _placement(encode_fen(fen)[0])
        if key not in seen:
            pools[row["kind"], row["wdl"]].append(fen)
            seen.add(key)
    rng = random.Random(SEED)
    fens = []
    for (kind, wdl), pool in pools.items():
        for fen in rng.sample(pool, per_group):
            board = chess.Board(fen)
            if (not board.is_valid() or board.halfmove_clock or board.outcome()
                    or chess.syzygy.normalize_tablename(chess.syzygy.calc_key(board)) != kind
                    or tablebase.probe_wdl(board) != wdl):
                raise ValueError(f"Incorrect diagnostic start {fen}")
            fens.append(fen)
    return fens


def prepare(work):
    rows, options = load_sources(work)
    protected = list(line_placements(rows, options))
    if len(protected) != 53010 + 66:
        raise ValueError("Unexpected V45 path count")
    previous = [encode_fen(fen)[0] for panel in ("endgames", "extra")
                for fen in json.loads((work / "v60" / panel / "starts.json").read_text())]
    with chess.syzygy.open_tablebase(str(work / "v46/tables")) as tablebase:
        with (work / "v46/diagnostic.jsonl").open() as stream:
            fens = select_starts(map(json.loads, stream), protected + previous, tablebase)
    protected.extend(encode_fen(fen)[0] for fen in fens)
    out = work / "v61"
    out.mkdir(exist_ok=True)
    paths = out / "protected.npz"
    starts = out / "endgame_starts.json"
    if paths.exists() or starts.exists():
        raise FileExistsError("Confirmation panels already exist")
    contents = json.dumps(fens, indent=2) + "\n"
    if hashlib.sha256(contents.encode()).hexdigest() != STARTS_SHA256:
        raise ValueError("Endgame selection differs from the frozen sample")
    starts.write_text(contents)
    np.savez(paths, x=np.stack(protected))
    print(len(protected), digest(paths), len(fens), digest(starts), flush=True)


def tactics(player, rows, options, *, batch=128):
    """Check every solver decision on the reference line, even after a miss."""
    originals = [row["original"] for row in rows]
    cases = {row["PuzzleId"]: dict(moves=[], correct=[]) for row in originals}
    if batch <= 0 or not rows or len(cases) != len(rows):
        raise ValueError("Expected unique puzzles and a positive batch size")
    pending = _decisions(originals)
    while chunk := list(islice(pending, batch)):
        moves = player([item[1] for item in chunk])
        for (index, board, target, _, final), move in zip(chunk, moves, strict=True):
            if move not in board.legal_moves:
                raise ValueError(f"Illegal puzzle move {move}")
            puzzle = originals[index]["PuzzleId"]
            case = cases[puzzle]
            case["moves"].append(move.uci())
            accepted = options.get((puzzle, len(case["moves"])), ())
            case["correct"].append(move == target or (final and move.uci() in accepted))
    for case in cases.values():
        case.update(first=case["correct"][0], solved=all(case["correct"]))
    summary = dict(total=len(cases), first=sum(c["first"] for c in cases.values()),
                   solved=sum(c["solved"] for c in cases.values()),
                   decisions=sum(len(c["correct"]) for c in cases.values()))
    return summary, cases


def endgames(player, fens, tablebase):
    # With one pawn, at most six advances and two captures reset the draw clock.
    # The referee claims by 100 reversible plies. A cap indicates a broken run.
    records = []
    summary = evaluate(player, fens, tablebase, seed=SEED, cap=1000, records=records)
    if summary["incomplete"] or len(set(fens)) != len(fens):
        raise ValueError("Expected unique endgames played to termination")
    cases = {}
    for record in records:
        fen = record.pop("fen")
        board = chess.Board(fen)
        kind = chess.syzygy.normalize_tablename(chess.syzygy.calc_key(board))
        score = {"1/2-1/2": .5, "1-0": int(board.turn), "0-1": int(not board.turn)}[record["result"]]
        cases[fen] = dict(**record, kind=kind, score=score,
                          success=score >= (1 if record["wdl"] == 2 else .5))
    return summary, cases


def panel_player(weights, expected):
    """Use the match policy for both new fits and released opponents."""
    predict, meta = load(weights)
    if meta["weights_sha256"] != expected:
        raise ValueError("Checkpoint changed before panel evaluation")

    def player(boards):
        for i in range(0, len(boards), 128):
            yield from predict(boards[i:i + 128])

    return player


def score(work, weights, out):
    if out.exists():
        raise FileExistsError(out)
    starts = work / "v61/endgame_starts.json"
    if digest(starts) != STARTS_SHA256:
        raise ValueError("Changed endgame starts")
    fens = json.loads(starts.read_text())
    rows, options = load_sources(work)
    fingerprint = digest(weights)

    import mlx.core as mx
    with mx.stream(mx.cpu):
        player = panel_player(weights, fingerprint)
        tactical, puzzles = tactics(player, rows, options)
        print("Puzzles", tactical, flush=True)
        with chess.syzygy.open_tablebase(str(work / "v46/tables")) as tablebase:
            conversion, games = endgames(player, fens, tablebase)
        print("Endgames", conversion, flush=True)

    report = dict(weights_sha256=fingerprint, starts_sha256=STARTS_SHA256, sources=SOURCES,
                  device="cpu", seed=SEED, summary=dict(puzzles=tactical, endgames=conversion),
                  puzzles=puzzles, endgames=games)
    out.parent.mkdir(parents=True, exist_ok=True)
    save(out, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path(__file__).resolve().parents[3] / "work")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--weights", type=Path)
    parser.add_argument("--out", type=Path, help="Fresh JSON file for the keyed results")
    args = parser.parse_args()
    if args.prepare:
        if args.out:
            parser.error("--prepare writes to v61 under --work")
        prepare(args.work)
    elif args.out:
        score(args.work, args.weights, args.out)
    else:
        parser.error("--weights requires --out")


if __name__ == "__main__":
    main()
