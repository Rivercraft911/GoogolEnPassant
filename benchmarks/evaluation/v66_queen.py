"""Measure Book 180M on the V64 graph, without touching earlier solve directories."""
import argparse
from pathlib import Path

import chess
import mlx.core as mx
import numpy as np

from benchmarks.data import v64_queen as q
from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import v64_queen_solve as base, v66
from benchmarks.evaluation.rev2_matches import digest, read, save


def graph_at(work):
    check(work/"v64/queen/data/manifest.json", "fdf588df19c5d63fd4547b2a9102f511312e71fb21cedbfb1d287be72a614fe7")
    return q.load_data(work)


def infer(work):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(512 << 20)
    folder = work/"v66/queen"
    folder.mkdir(parents=True, exist_ok=True)
    path = v66.player(work, "180m")
    graph = graph_at(work)
    stop = lambda: v66.guard(work)
    save(folder/"plan.json", dict(**v66.identity(path), device="cpu", batch=base.BATCH,
                                  mlx=mx.__version__, chess=chess.__version__,
                                  evaluator=digest(Path(base.__file__)), solver=digest(Path(q.__file__)),
                                  source=digest(Path(__file__))))
    if (folder/"solve.json").exists():
        if read(folder/"solve.json")["plan"] != digest(folder/"plan.json"):
            raise ValueError("Different policy")
        return base.load_table(folder)
    action, details = base.infer(v66.at_depth(path, 2), graph, folder, stop)
    table = base.solved(graph, action, stop)
    dest = folder/"ranks.npz"
    with dest.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream, **table)
    dest.with_suffix(".tmp").replace(dest)
    save(folder/"solve.json", dict(**details, ranks=digest(dest), plan=digest(folder/"plan.json")))
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=v66.WORK)
    print((infer(p.parse_args().work.resolve())["a"] < q.INF).sum(1))
