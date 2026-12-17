"""V59 decision for the million-position Echo 2 comparison."""

from math import fsum, isfinite
import re


SEEDS = (5901, 5902, 5903)
BUDGETS = {"full128": 1_000_000, "replay128": 1_187_500}
PANEL = 8192


def _number(x):
    return type(x) in (int, float) and isfinite(x)


def _pairs(rows):
    fits = {}
    for row in rows:
        arm, seed = row.get("model"), row.get("seed")
        if (arm not in BUDGETS or type(seed) is not int or seed not in SEEDS
                or (arm, seed) in fits):
            raise ValueError("Unexpected or duplicate trial")
        n = BUDGETS[arm]
        expected = dict(batch=128, params=469398, steps=(n + 127) // 128,
                        positions=n, dev_positions=PANEL)
        if row.get("inference") != "centered" or any(
                type(row.get(k)) is not int or row[k] != v for k, v in expected.items()):
            raise ValueError("Trial settings do not match V59")
        for k in ("source", "init", "first_pass", "order"):
            if not isinstance(row.get(k), str) or not re.fullmatch("[0-9a-f]{64}", row[k]):
                raise ValueError(f"Invalid {k} digest")
        if (row["first_pass"] == row["order"]) != (arm == "full128"):
            raise ValueError("Training order does not match the replay condition")
        if (not _number(row.get("train_s")) or row["train_s"] <= 0
                or not _number(row.get("ce")) or row["ce"] < 0
                or any(type(row.get(k)) is not int or row[k] < 0 for k in ("hits", "unscored"))
                or row["hits"] + row["unscored"] > PANEL):
            raise ValueError("Invalid time, loss or hit counts")
        fits[arm, seed] = row
    if len(fits) != 6 or len({r["source"] for r in fits.values()}) != 1:
        raise ValueError("Expected six fits on one source")
    pairs = [(fits["full128", s], fits["replay128", s]) for s in SEEDS]
    for key in ("init", "first_pass"):
        if any(a[key] != b[key] for a, b in pairs) or len({a[key] for a, b in pairs}) != 3:
            raise ValueError(f"Unmatched or reused {key}")
    return pairs


def decide(rows, engine_delta):
    """Apply the frozen launch rule to verified fits. All deltas are replay minus full."""
    if not _number(engine_delta) or abs(engine_delta) > 100:
        raise ValueError("Expected a finite engine difference in points per 100")
    pairs = _pairs(rows)
    seconds = fsum(b["train_s"] - a["train_s"] for a, b in pairs)
    loss = fsum(b["ce"] - a["ce"] for a, b in pairs) / len(pairs)
    wins = sum(b["ce"] < a["ce"] for a, b in pairs)
    hits = sum(b["hits"] - a["hits"] for a, b in pairs)
    requirements = dict(time=seconds <= 0, mean_loss=loss < 0, seeds=wins >= 2,
                        hits=hits >= 0, engine=engine_delta >= 0)
    return dict(passed=all(requirements.values()), requirements=requirements,
                total_seconds_delta=seconds, mean_ce_delta=loss, seeds_with_lower_loss=wins,
                total_hits_delta=hits, engine_delta=engine_delta)
