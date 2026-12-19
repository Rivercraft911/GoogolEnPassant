"""Validate the 180M selection and assemble a chosen 500K block from the SSD on demand."""

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import BLOCK, FIELDS, check
from benchmarks.data.rev2_openings import PINS
from benchmarks.data.rev2_scale_pool import TARGET
from benchmarks.data.rev2_supply import MASK
from benchmarks.evaluation.rev2_matches import digest, read, save
from gep.data.prepare import validate_inputs


def verify_segments(counts, batches, width=BLOCK):
    """Check ordered coverage independently of the planner, including skipped and split sources."""
    if width < 1 or any(type(count) is not int or count < 0 or count > width for count in counts):
        raise ValueError("Invalid source counts")
    offset = np.cumsum([0, *counts]).tolist()
    if len(batches) * width != offset[-1]:
        raise ValueError("Wrong number of shards")
    cursor = 0
    for i, batch in enumerate(batches):
        for src, lo, hi in batch:
            if (any(type(v) is not int for v in (src, lo, hi)) or not 0 <= src < len(counts)
                    or not 0 <= lo < hi <= counts[src] or offset[src] + lo != cursor):
                raise ValueError("Invalid segment or missing or repeated training rows")
            cursor += hi - lo
        if cursor != (i + 1) * width:
            raise ValueError("Unexpected batch boundary")


class Selection:
    def __init__(self, work, folder, summary_hash):
        report = read(check(folder / "summary.json", summary_hash))
        inputs = read(folder / "inputs.json")
        self.plan = read(check(folder / "plan.json", report["plan"]))
        if (self.plan["inputs"] != digest(folder / "inputs.json") or self.plan["mask"] != report["mask"]
                or report["target"] != TARGET or report["base"] != MASK
                or any(report[key] != value for key, value in inputs.items())):
            raise ValueError("Changed selection inputs")
        for key, sha in inputs["excluded"].items():
            check(work / key, sha)
        if "holdout" in inputs:
            from benchmarks.data.rev2_scale_pool import holdout_books
            extra = holdout_books(work, inputs["holdout"])
            if not extra.items() <= inputs["excluded"].items():
                raise ValueError("Missing opening protections")
        self.folder = work / "v7/ready/200m"
        proof = read(check(work / "v44/sweep.json", PINS["v44/sweep.json"]))
        if report["sources"] != proof["manifest"]:
            raise ValueError("Wrong corpus")
        self.sources = read(check(self.folder / "manifest.json", report["sources"]))["archives"]
        self.mask = np.load(check(folder / "selected.npy", report["mask"]), allow_pickle=False)
        base = np.load(check(work / "v44/keep.npy", MASK), allow_pickle=False)
        if self.mask.dtype != np.uint8 or self.mask.shape != base.shape or np.any(self.mask & ~base):
            raise ValueError("Bad mask or rows outside the audited corpus")
        counts = [int(np.unpackbits(row).sum()) for row in self.mask]
        if sum(counts) != TARGET or len(counts) != 400 or counts != self.plan["counts"]:
            raise ValueError("Unexpected training set size")
        verify_segments(counts, self.plan["batches"])

    def load(self, index):
        if not 0 <= index < len(self.plan["batches"]):
            raise IndexError("Expected a valid zero-based training block")
        arrays = {key: [] for key in FIELDS}
        for part, lo, hi in self.plan["batches"][index]:
            item = self.sources[f"part{part:02d}"]
            raw = (self.folder / item["file"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != item["sha256"] or item["rows"] != BLOCK:
                raise ValueError("Changed source")
            which = np.flatnonzero(np.unpackbits(self.mask[part]))[lo:hi]
            with np.load(io.BytesIO(raw), allow_pickle=False) as source:
                for key in arrays:
                    arrays[key].append(source[key][which])
            del raw
        batch = {key: np.concatenate(values) for key, values in arrays.items()}
        legal = validate_inputs(*(batch[key] for key in ("x", "aux", "m", "count")), minimum=2)
        score = batch["score"]
        if (len(batch["x"]) != BLOCK or score.shape != legal.shape or not np.isfinite(score).all()
                or np.any(score[~legal] != -1) or np.any(score.max(1) < 0) or np.any(score > 1)):
            raise ValueError("Unexpected training data")
        return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--summary-sha256", required=True)
    args = parser.parse_args()
    selected = Selection(args.work, args.pool, args.summary_sha256)
    probes = {}
    for i in (0, 59, 119, 239, 359):
        if (args.work / "v63/control/STOP").exists() or (args.pool / "STOP").exists():
            raise SystemExit("Stop requested")
        data = selected.load(i)
        probes[str(i)] = {key: hashlib.sha256(x.tobytes()).hexdigest() for key, x in data.items()}
        print(i, len(data["x"]), "rows checked", flush=True)
        del data
    save(args.pool / "verification.json", dict(summary=args.summary_sha256, probes=probes))


if __name__ == "__main__":
    main()
