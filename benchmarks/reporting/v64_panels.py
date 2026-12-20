"""Compare ordinary decisions, public lines and complete endings at finished local budgets."""

import argparse
from pathlib import Path

import chess
import numpy as np

from benchmarks.evaluation import v64_endpoints as endpoints
from benchmarks.evaluation.rev2_matches import digest, save
from benchmarks.reporting.rev2_comparison import paired


COUNTS = {"hits": 8192, "loss": 8192, "puzzles": 10_000, "wins": 256, "draws": 256}


def summarize(cases):
    if set(cases) != set(COUNTS):
        raise ValueError("Incomplete development panels")
    out = {}
    for key, n in COUNTS.items():
        series = np.asarray(cases[key], dtype=float)
        if (series.shape != (n,) or not np.isfinite(series).all() or np.any(series < 0)
                or (key != "loss" and not np.isin(series, [0., 1.]).all())):
            raise ValueError("Invalid or truncated development measurements")
        out[key] = dict(n=n, mean=float(series.mean()))
        if key != "loss":
            out[key]["count"] = int(series.sum())
    return out


def changes(cases, latest):
    """Within-case intervals are conditional on this seed and this public panel."""
    measures = {m: summarize(rows) for m, rows in cases.items()}
    if not cases or max(cases) != latest:
        raise ValueError("Missing latest budget")
    comparisons = {}
    for m, rows in cases.items():
        if m == latest:
            continue
        comparisons[f"{latest}m-{m}m"] = {
            k: paired([cases[latest][k]], [rows[k]]) for k in COUNTS
        }
    return {str(m): v for m, v in measures.items()}, comparisons


def cpu_protocol():
    import mlx.core as mx
    from benchmarks.evaluation import rev2_dev_checks as dev
    return dict(sources=dev.SOURCES, evaluator=digest(Path(dev.__file__)), device="cpu",
                mlx=mx.__version__, numpy=np.__version__, chess=chess.__version__)


def run(work, fit, earlier):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550 * 2**20)
    from benchmarks.evaluation import rev2_dev_checks as dev
    endpoints.guard(work)
    current = endpoints.finished(work, fit)
    fits = endpoints.cohort(current, [endpoints.finished(work, p) for p in earlier])
    checks = dev.panels(work)
    protocol = cpu_protocol()
    root = work/"v64/scale-eval/panels"
    references, cases = {}, {}
    for m, player in fits.items():
        endpoints.guard(work)
        raw, cases[m] = dev.score(player.weights.parent, player.row, checks, root, protocol)
        references[str(m)] = dict(**player.identity(), checks={
            k: raw[k]["sha256"] for k in checks
        })
    stats, comparisons = changes(cases, current.millions)
    endpoints.guard(work)
    return dict(role="development", seed=current.seed, millions=current.millions, protocol=protocol,
                fits=references, stats=stats, comparisons=comparisons)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--fit", required=True, type=Path)
    p.add_argument("--previous", type=Path, action="append", default=[])
    args = p.parse_args()
    data = run(args.work, args.fit, args.previous)
    out = args.work/"v64/scale-eval"/f"book-{data['seed']}-{data['millions']}m-panels.json"
    save(out, data)
    print(out, digest(out), data["stats"][str(data["millions"])])


if __name__ == "__main__":
    main()
