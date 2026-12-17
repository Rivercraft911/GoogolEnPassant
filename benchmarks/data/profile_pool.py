"""Describe training shards without opening either evaluation split."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def profile(root, manifest=None):
    counts, choices = Counter(), Counter()
    files = sorted(root.glob("part[0-9][0-9].npz"))
    expected = [f"part{i:02}.npz" for i in range(20)]
    if [p.name for p in files] != expected:
        raise ValueError("Expected part00 through part19")
    for path in files:
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        info = json.loads(path.with_suffix(".json").read_text())
        if info["sha256"] != sha or manifest and manifest["files"][path.name]["sha256"] != sha:
            raise ValueError(f"Wrong digest for {path.name}")
        with np.load(path, allow_pickle=False) as shard:
            pieces = np.count_nonzero(shard["x"], axis=1)
            moves = shard["count"]
            labels = (shard["score"] >= 0).sum(axis=1)
        if len(labels) != 500000 or labels.min() < 1 or labels.max() > 5 or (labels > moves).any():
            raise ValueError(f"Unexpected labels in {path.name}")
        counts.update(positions=len(labels), scored_moves=int(labels.sum()), legal_moves=int(moves.sum()),
                      pieces_2_7=int((pieces <= 7).sum()), pieces_8_16=int(((pieces >= 8) & (pieces <= 16)).sum()),
                      pieces_17_24=int(((pieces >= 17) & (pieces <= 24)).sum()),
                      pieces_25_32=int((pieces >= 25).sum()), multi=int((labels > 1).sum()))
        choices.update({str(i): int(k) for i, k in enumerate(np.bincount(labels, minlength=6)) if i})
    return dict(counts, label_histogram=dict(choices))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    expected_files = json.loads(args.manifest.read_text()) if args.manifest else None
    print(json.dumps(profile(args.root, expected_files), indent=2))
