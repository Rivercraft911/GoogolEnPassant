"""Estimate paid work from measured BT4 and student jobs. No launch decisions."""

from math import isfinite

from benchmarks.data.rev2_bt4 import EXPORTS
from benchmarks.models.rev2 import SPRINT
from benchmarks.reporting.rev2_sprint import GPUS, HOST, PILOT_S, PILOT_USD, RESERVE
from benchmarks.training.rev2_hybrid import PROBES


def estimate(gpu, report, budget):
    """Count staging, label generation, complete student fits and 10% headroom.

    The Mac runs head-to-head matches, the matched teacher test, taper and
    the final Blunder pair. These are GPU-seconds, not overnight elapsed time.
    """
    metrics = report["metrics"]
    teacher = metrics["teacher"]
    fits = metrics["fits"]
    steps = metrics["variants"]
    if (report["job"]["stage"] != "hybrid-pilot" or report["job"]["gpu"] != gpu
            or set(metrics["parity"]) != {"blunder", "book"}
            or any(set(p) != {"fp32", "bf16"} for p in metrics["parity"].values())
            or teacher["rows"] != 500_000 or EXPORTS.get(teacher["teacher_export"]) != "f16"
            or set(steps) != set(SPRINT) or set(fits) != set(PROBES)):
        raise ValueError("Incomplete hybrid calibration")
    for name, (size, n, _) in PROBES.items():
        f = fits[name]
        if f["size"] != size or f["positions"] != n or f["steps"] != (n + 511) // 512:
            raise ValueError("Unmatched calibration job")
    seconds = {k: row["seconds_per_update"] for k, row in steps.items()}
    setup = report["setup_s"]
    times = [setup, teacher["total_s"], *seconds.values(), *(f["fit_s"] for f in fits.values())]
    if (not all(isfinite(t) and 0 < t < PILOT_S for t in times)
            or not 0 < report["elapsed_s"] <= PILOT_S or not PILOT_USD + RESERVE < budget <= 32):
        raise ValueError("Invalid calibrated seconds or budget")
    # Scale the two-shard setup for each fresh worker. Include initialization and
    # validation in every half-million unit rather than extrapolating peak speeds.
    cost = GPUS[gpu] + HOST
    unit = {k: f["fit_s"] * (500_000 / f["positions"]) + setup / 2 for k, f in fits.items()}
    label = teacher["total_s"] + setup / 2
    ratios = [max(1., t / seconds["echo"]) for t in seconds.values()]
    parts = dict(first_labels=10 * label, remaining_labels=10 * label,
                 architectures=20 * sum(ratios) * unit["blunder"],
                 pure_teacher=20 * unit["blunder"], regret_controls=40 * unit["regret"],
                 book=40 * (1 + max(ratios)) * unit["book"])
    usd = {k: t * 1.1 * cost for k, t in parts.items()}
    fixed = PILOT_USD + RESERVE
    total = fixed + sum(usd.values())
    return dict(gpu=gpu, mode=metrics["mode"], gpu_seconds={k: t * 1.1 for k, t in parts.items()},
                usd=usd, pilot_and_reserve=fixed, through_first_labels=fixed + usd["first_labels"],
                total=total, without_regret=total - usd["regret_controls"],
                first_labels_in_budget=fixed + usd["first_labels"] <= budget, full_in_budget=total <= budget)


def plan(reports, budget):
    """Recommend only a first 5M label pass. Never authorize follow-on fits."""
    estimates = {k: estimate(k, v, budget) for k, v in reports.items()}
    allowed = [k for k, p in estimates.items() if p["first_labels_in_budget"]]
    best = min(allowed, key=lambda k: estimates[k]["through_first_labels"], default=None)
    return dict(label_gpu=best, estimates=estimates)
