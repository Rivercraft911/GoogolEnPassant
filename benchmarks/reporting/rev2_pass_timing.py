"""Time alternate inference depths against the trained depth on the same CPU boards."""

import argparse
import hashlib
from pathlib import Path
import platform

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import rev2_cost_checks as costs, rev2_passes as passes
from benchmarks.selfplay.half_arena import choices
from benchmarks.training.rev2 import load_model


def describe(times):
    """Pool all three seeds. The first dimension contains the altered and ordinary player."""
    if (times.ndim != 4 or times.shape[:3] != (2, 3, 3) or not times.shape[-1]
            or times.dtype.kind != "i" or (times <= 0).any()):
        raise ValueError("Missing or invalid clock readings")
    result = {}
    for name, ns in zip(("altered", "ordinary"), times, strict=True):
        result[name] = dict(median_ms=float(np.median(ns)/1e6), p95_ms=float(np.quantile(ns, .95)/1e6),
                            by_seed_ms=(np.median(ns, axis=(1, 2))/1e6).tolist())
    return dict(**result, relative=result["altered"]["median_ms"]/result["ordinary"]["median_ms"])


def measure(board_list, path, depth, guard):
    first, second = load_model(path), load_model(path)

    def run(player):
        def a(batch):
            return list(choices(player, batch))

        def b(batch):
            return list(choices(second, batch))

        return costs.measure(board_list, (a, b), guard)

    return passes.override(first, depth, run)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--plan-sha256", required=True)
    args = p.parse_args()
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550 * 2**20)
    work = args.work.resolve()
    root = work/"v63/passes"
    spec, paths, _ = passes.design(work)
    if spec != read(check(root/"plan.json", args.plan_sha256)):
        raise ValueError("Different players or protocol")
    folder = root / "timings"
    folder.mkdir(exist_ok=True)
    boards = costs.latency_boards(work)
    key = dict(plan=args.plan_sha256, code=digest(Path(__file__)), method=digest(Path(costs.__file__)),
               processor=platform.machine(), platform=platform.system(), batch=1, repeats=3, warmup=32,
               panel=hashlib.sha256("\n".join(b.fen() for b in boards).encode()).hexdigest(), cases=len(boards))

    def guard():
        if any((place/"STOP").exists() for place in (root, folder, work/"v63/control", work/"v27/control")):
            raise SystemExit("Stop requested")

    results, receipts = {}, {}
    for name in passes.SIZES:
        samples = {d: [] for d in passes.DEPTHS}
        for i, path in enumerate(paths[name]):
            # Rotate the three comparison orders so one depth is not always first.
            for d in passes.DEPTHS[i:] + passes.DEPTHS[:i]:
                guard()
                sha = spec["players"][name][i]["weights"]
                check(path, sha)
                record = dict(key, weights=sha, eval_passes=d)
                file = folder / f"{name}-{i}-{d}.json"
                if not file.exists():
                    ns = measure(boards, path, d, guard).tolist()
                    check(path, sha)
                    save(file, dict(spec=record, ns=ns, stamp=costs.stamp([record, ns])))
                data = read(file)
                ns = np.asarray(data["ns"])
                if (record != data["spec"] or data["stamp"] != costs.stamp([record, data["ns"]])
                        or ns.shape != (2, 3, len(boards))):
                    raise ValueError("Changed timing inputs")
                samples[d].append(ns)
                receipts[file.name] = digest(file)
                print(name, i, d, (np.median(ns, axis=(1, 2))/1e6).tolist(), flush=True)
        results[name] = {str(d): describe(np.stack(group, axis=1)) for d, group in samples.items()}
    save(root/"timing.json", dict(**key, results=results, receipts=receipts))


if __name__ == "__main__":
    main()
