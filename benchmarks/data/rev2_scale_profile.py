"""Measure lossless input compression on a complete V61 block and samples of the new index."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from benchmarks.data.rev2_cache import BLOCK, check
from benchmarks.data.rev2_scale_cache import write_block
from benchmarks.data.rev2_scale_read import Selection
from benchmarks.data.rev2_sprint import MANIFEST
from benchmarks.evaluation.rev2_matches import L1, digest, l1_long, read, save


def profile(src, folder):
    """Compare all arrays as seen by the existing optimizer, including the mixed targets."""
    import mlx.core as mx
    from benchmarks.training.rev2 import load_inputs

    with np.load(src, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    n = len(data["x"])
    dst = folder / "compact.npz"
    write_block(dst, data)
    del data
    report = dict(rows=n, source=digest(src), compact=digest(dst), raw_bytes=src.stat().st_size,
                  compact_bytes=dst.stat().st_size, checks={})
    for blend in (0., .8):
        stats = []
        for path in (src, dst):
            start = monotonic()
            arrays = load_inputs(path, n, blend)
            mx.eval(arrays)
            elapsed = monotonic() - start
            fingerprints = [hashlib.sha256(np.ascontiguousarray(a)).hexdigest() for a in arrays]
            stats.append((fingerprints, elapsed))
            del arrays
        if stats[0][0] != stats[1][0] or len(stats[0][0]) != 6:
            raise ValueError("Optimizer sees different inputs after compression")
        report["checks"][str(blend)] = dict(tensors=stats[0][0], raw_s=stats[0][1], compact_s=stats[1][1])
    print("Verified", n, "rows,", report["compact_bytes"], "bytes", flush=True)
    return report


def run(work, summary, out):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550 * 2**20)
    from benchmarks.data.teacher_cache import compiled_teacher, legal_targets

    def guard():
        if (work/"v63/control/STOP").exists():
            raise SystemExit("Stop requested")

    guard()
    selected = Selection(work, work/"v63/scale-pool", summary)
    base = work/"v61/data"
    entry = read(check(base/"manifest20.json", MANIFEST))["shards"][0]
    reference = check(base/entry["file"], entry["sha256"])
    predict = compiled_teacher(l1_long(check(work/"v23/kilroy/weights.safetensors", L1), square_logits=True))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        first = profile(reference, Path(tmp))
    ids = np.linspace(0, BLOCK - 1, 8192, dtype=np.int32)
    probes = {}
    for idx in (0, 59, 119, 239, 359):
        guard()
        rows = {k: v[ids] for k, v in selected.load(idx).items()}
        rows["teacher"] = legal_targets(predict, rows, check=guard)
        with TemporaryDirectory(dir=out.parent) as tmp:
            src = Path(tmp)/"raw.npz"
            np.savez(src, **rows)
            probes[str(idx)] = profile(src, Path(tmp))
    save(out, dict(selection=summary, device="cpu", teacher=L1, mlx=mx.__version__,
                   index="8192 evenly spaced rows per selected block", original=first, probes=probes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--summary-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.work.resolve(), args.summary_sha256, args.out)


if __name__ == "__main__":
    main()
