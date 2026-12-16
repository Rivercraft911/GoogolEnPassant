"""Build trainer-compatible views of verified v5, v6 and v7 archives on one volume."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(value, why):
    if not value:
        raise ValueError(why)


def inspect(folder, shards, held_out):
    seal = read(folder / "verified.json")
    rows = shards * 500_000
    total = rows + 2 * held_out
    check(seal["train_rows"] == rows and seal["all_unique"] == total and
          seal["replayed"] == total and seal["prior_overlap"] == 0 and
          seal["between_split_overlap"] == 0 and
          seal["dev_rows"] == seal["blind_rows"] == held_out, f"Unexpected audit at {folder}")
    for filename, digest in seal["manifests"].items():
        check(Path(filename).name == filename and sha(folder / filename) == digest,
              f"Changed manifest {filename}")
    meta = read(folder / "complete.json")
    parts = [f"part{i:02}" for i in range(shards)]
    names = parts + (["dev", "blind"] if held_out else [])
    check(set(meta["archives"]) == set(names), "Incorrect split names")
    files = {}
    for name in names:
        path = folder / f"{name}.npz"
        marker = path.with_suffix(".json")
        check(sha(marker) == meta["archives"][name], f"Changed marker for {path}")
        info = read(marker)
        check(info["file"] == path.name and info["bytes"] == path.stat().st_size and
              info["rows"] == (held_out if name in ("dev", "blind") else 500_000) and
              sha(path) == info["sha256"], f"Changed archive {path}")
        files[name] = (path, info["sha256"], info["rows"])
    return files


def choose(count, seed):
    """The two views overlap. Each individual view uses each training file once."""
    check(count in (180, 200), "Expected 180 or 200 million boards")
    order = [("v7", f"part{i:02}") for i in range(360)]
    if count == 200:
        order += [(v, f"part{i:02}") for v in ("v5", "v6") for i in range(20)]
    random.Random(seed).shuffle(order)
    check(len(order) == len(set(order)) == 2 * count, "Repeated archive")
    plan = {f"part{i:02}": source for i, source in enumerate(order)}
    plan.update(dev=("v6", "dev"), blind=("v6", "blind"))
    return plan


def materialize(folder, count, parts, files, roots, seed):
    folder.mkdir()
    mapping = {}
    seen = set()
    for name, (version, origin) in parts.items():
        path, digest, n = files[version][origin]
        check(digest not in seen, "Duplicate archive fingerprint")
        seen.add(digest)
        dest = folder / (name + ".npz")
        os.link(path, dest)
        check(path.samefile(dest), "Unexpected file copy")
        info = dict(file=dest.name, sha256=digest, rows=n, bytes=dest.stat().st_size,
                    source_version=version, source_archive=origin)
        dest.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
        mapping[name] = info
    manifest = dict(seed=seed, train_rows=count * 1_000_000,
                    verified_sources=roots, archives=mapping)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def publish(work, dest, seed=701):
    """Expose both views with one rename, only after the full archive checks pass."""
    if dest.exists():
        raise FileExistsError(dest)
    directories = {v: work / v / "data" for v in ("v5", "v6", "v7")}
    roots = {v: sha(folder / "verified.json") for v, folder in directories.items()}
    proof = read(directories["v7"] / "verified.json")
    check(proof["prior_manifest"] == roots["v6"] and proof["exercise_overlap"] == 0 and
          read(directories["v6"] / "lineage.json")["previous"] == roots["v5"],
          "Unrelated verification roots")
    files = {v: inspect(directories[v], 360 if v == "v7" else 20,
                        0 if v == "v7" else 32768) for v in directories}
    with tempfile.TemporaryDirectory(prefix=".pool-", dir=dest.parent) as temp:
        staging = Path(temp) / "ready"
        staging.mkdir()
        for count in (180, 200):
            materialize(staging / f"{count}m", count, choose(count, seed), files, roots, seed)
        check(roots == {v: sha(p / "verified.json") for v, p in directories.items()},
              "Verification roots changed during assembly")
        check(not dest.exists(), "Destination exists")
        staging.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--seed", default=701, type=int)
    args = parser.parse_args()
    publish(args.work, args.dest, args.seed)
