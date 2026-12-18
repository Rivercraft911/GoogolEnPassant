"""Draw and pin the training and development sets for the KQvK distance trial."""
import argparse
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import chess
import chess.syzygy
import numpy as np

from benchmarks.data.finish_positions import draw_board, key, protection
from benchmarks.data.queen_distance import labels, solve
from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.conversion import _wdl
from gep.training.core import digest, save_json


def guard(work):
    if (work / "v63/control/STOP").exists():
        raise SystemExit("STOP requested")


def queen_rows(rng, count, deny, index, distance, stop):
    rows = []
    counts = {True: 0, False: 0}
    for attempt in range(count*10000):
        if attempt % 256 == 0:
            stop()
        b = draw_board(rng, before=False, extra=False)
        if not b.is_valid() or b.is_game_over():
            continue
        row = labels(b, index, distance)
        if row is None or len(row["winning"]) == len(row["optimal"]) or counts[row["stale"]] >= count:
            continue
        ident = key(b)
        if ident not in deny:
            deny.add(ident)
            rows.append(dict(fen=b.fen(), **row))
            counts[row["stale"]] += 1
        if len(rows) == 2*count:
            return rows
    raise RuntimeError(f"Insufficient training placements: {counts}")


def pawn_roots(rng, tb, deny, stop):
    need = {(False, 2): 128, (False, 0): 64, (True, 2): 64, (True, 0): 32}
    rows = []
    for attempt in range(1_000_000):
        if attempt % 256 == 0:
            stop()
        extra = rng.choice(sorted({extra for extra, _ in need}))
        b = draw_board(rng, before=True, extra=extra)
        if not b.is_valid() or b.is_game_over() or b.legal_moves.count() < 2:
            continue
        tag = (extra, _wdl(b, tb))
        if tag not in need:
            continue
        ident = key(b)
        if ident in deny:
            continue
        deny.add(ident)
        rows.append(dict(fen=b.fen(), bishop=extra, wdl=tag[1]))
        need[tag] -= 1
        if need[tag] == 0:
            del need[tag]
        if not need:
            return rows
    raise RuntimeError(f"Not enough grading roots: {need}")


def generate(work, out):
    stop = lambda: guard(work)
    stop()
    if out.exists():
        raise FileExistsError(out)
    prior = work / "v63/finish/data"
    previous = json.loads((prior / "manifest.json").read_text())
    deny = protection(work)
    for file in ("train", "starts"):
        items = json.loads(check(prior / (file+".json"), previous[file]).read_text())
        deny.update(key(chess.Board(r["fen"])) for r in items)
    with chess.syzygy.open_tablebase(str(work / "v46/tables")) as tb:
        index, distance, verification = solve(tb, stop)
        rng = random.Random(630419)
        starts = pawn_roots(rng, tb, deny, stop)
        choices = queen_rows(rng, 128, deny, index, distance, stop)
        train = queen_rows(rng, 256, deny, index, distance, stop)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "input"
        stage.mkdir()
        for file, rows in (("starts", starts), ("choices", choices), ("train", train)):
            save_json(stage / (file+".json"), rows)
        np.savez(stage / "table.npz", index=index, distance=distance)
        files = {x.name: digest(x) for x in sorted(stage.iterdir())}
        save_json(stage / "manifest.json", dict(seed=630419, files=files, solver=verification,
                  previous=digest(prior / "manifest.json"), generator=digest(__file__),
                  solver_sha256=digest(Path(__file__).with_name("queen_distance.py"))))
        stage.rename(out)
    print(verification, files, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    generate(**vars(p.parse_args()))
