"""Local Book players and shared development inputs. Never update a release."""
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_dev_checks as cases
from benchmarks.evaluation.puzzle_cache import PuzzleCache
from benchmarks.evaluation.rev2_matches import digest, read
from benchmarks.evaluation.v64_rl import PIN, PUZZLES
from benchmarks.reporting import v64_errors
from benchmarks.training import rev2

WORK = Path(__file__).resolve().parents[3] / "work"
RESULTS = Path(__file__).resolve().parents[1] / "results"
DEPTHS = (*range(1, 17), 24, 32)
PLAYERS = {
    "180m": ("v65/book-6411-180m", "v65", "180"),
    **{f"{m}m": (f"v64/scale/book-6411-{m}m", "v64-recovery", str(m)) for m in (10, 30, 60)},
    "10m-full": ("v64/depth/6411/full", "v64-depth", "full"),
    "10m-late": ("v64/depth/6411/late", "v64-depth", "late"),
    "60m-late": ("v64/late/6411/late", "v64-late", "late"),
}


def guard(work):
    for flag in ("v63/control/STOP", "v64/STOP", "v66/STOP"):
        if (work / flag).exists():
            raise SystemExit(f"Paused by {flag}")


def player(work, name):
    location, study, key = PLAYERS[name]
    ref = read(RESULTS / (study + ".json"))["fits"][key]
    path = work / location / "model.safetensors"
    detail = read(check(path.with_suffix(".json"), ref["metadata"]))
    if (detail["weights_sha256"] != ref["weights"] or detail["params"] != 982214
            or detail["positions"] != int(name.split("m")[0]) * 1_000_000
            or detail["seed"] != 6411 or detail["passes"] != (3 if "-" in name else 2)):
        raise ValueError(f"Different frozen Book {name}")
    return check(path, ref["weights"])


def at_depth(path, depth):
    if type(depth) is not int or depth not in DEPTHS:
        raise ValueError("Unregistered pass count")
    model = rev2.load_model(path)
    if len(model.blocks) != 4 or model.cfg.dim != 144:
        raise ValueError("Expected Book")
    model.passes = depth
    return model


def panel_data(work):
    with np.load(check(work/cases.DEV, cases.SOURCES[cases.DEV])) as src:
        ordinary = {k: src[k] for k in ("x", "aux", "m", "count", "score")}
    with np.load(check(work/PUZZLES, PIN)) as src:
        panel = PuzzleCache(**dict(src))
    csv = check(work/cases.PUBLIC, cases.SOURCES[cases.PUBLIC])
    np.testing.assert_array_equal(panel.names, [p["PuzzleId"] for p in cases.puzzles.read_puzzles(csv)])
    data = read(RESULTS/"v64-recovery.json")
    flags = v64_errors.flags(v64_errors.receipts(work/"v64/scale-eval/rival-panels"),
                             data["protocol"], data["fits"]["l1"])
    if (len(ordinary["x"]), len(panel.names), int(flags.sum())) != (8192, 10000, 8085):
        raise ValueError("Changed development cases")
    return ordinary, panel, flags


def identity(path):
    meta = read(path.with_suffix(".json"))
    if digest(path) != meta["weights_sha256"] or meta["params"] != 982214:
        raise ValueError("Invalid checkpoint")
    return dict(weights=meta["weights_sha256"], metadata=digest(path.with_suffix(".json")),
                trained_passes=meta.get("training_depths", [meta["passes"]]))
