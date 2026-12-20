"""Bind a future, preregistered evaluation to the V64 files. This module starts no matches."""

from pathlib import Path

from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_sprint import MANIFEST
from benchmarks.data.v64_holdout import FILES_TO_SEAL
from benchmarks.data.v64_holdout_openings import SCALE, SUITE_NAMES, guard
from benchmarks.data.v64_holdout_panels import TABLES, verify_tables
from benchmarks.evaluation.rev2_matches import read

PINS = Path(__file__).resolve().parents[1] / "results/v64-holdout.json"


def verified(work):
    """Reject altered inputs, incomplete coverage and cross-study receipts."""
    guard(work)
    root = work / "v64/holdout"
    pins = read(PINS)
    spec = read(check(root / "manifest.json", pins["manifest"]))
    record = read(check(root / "verified.json", pins["verified"]))
    if (record["manifest"] != pins["manifest"] or spec["selection"] != SCALE
            or spec["historic"] != MANIFEST or spec["tables"] != TABLES
            or record["historic_rows"] != 10_000_000 or record["scale_rows"] != 180_000_000
            or record["contacts"] != 0 or spec["puzzles"] != record["checked_puzzles"]
            or spec["puzzles"] != 8192 or spec["endgames"] != record["repeated_endings"]
            or spec["endgames"] != 2048 or set(spec["suites"]) != set(SUITE_NAMES)
            or sum(s["starts"] for s in spec["suites"].values()) != 288
            or any(s["families"] != s["starts"] or s["largest"] != 1 for s in spec["suites"].values())
            or spec["suites"]["realistic"]["starts"] < 64
            or min(spec["suites"][s]["starts"] for s in ("balanced", "chaotic")) < 96
            or record["repeated_opening_grades"] != 2*sum(s["starts"] for s in spec["suites"].values())):
        raise ValueError("V64 holdout has not passed the required checks")
    for name in FILES_TO_SEAL:
        check(root / name, spec["files"][name])
    return root


def opening_files(work):
    """UCI histories only, one file per suite for rev2_matches."""
    root = verified(work)
    return {name: root / f"{name}.json" for name in SUITE_NAMES}


def panel_inputs(work):
    """Return puzzle rows, alternate mates, endgame FENs and the verified tablebase directory.

    Open the directory with chess.syzygy.open_tablebase before calling rev2_guardrails.endgames.
    """
    root = verified(work)
    rows = read(root / "puzzles.json")
    options = {(r["id"], r["solver_turn"]): set(r["mates"]) for r in read(root / "mate-options.json")}
    return rows, options, read(root / "endgames.json"), verify_tables(work)
