"""Placement masks for V66. Only the two opaque V64 exclusion lists are read."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from benchmarks.data import finish_positions, v64_rl
from benchmarks.data.game_split import _placement
from benchmarks.data.queen_distance import board_at
from benchmarks.data.rev2_cache import PROTECTED, check
from benchmarks.evaluation import v66, v66_games
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting.v64_rl_audit import denylist
from gep.board import encode_fen

MASK = "717fddc5439f6b03a94f07a3b8603204eab50f37c1dabe26583fdd0ed97f0b55"
QUEEN = "fdf588df19c5d63fd4547b2a9102f511312e71fb21cedbfb1d287be72a614fe7"


def views(pieces):
    """Cover all board symmetries when there are no pawns."""
    x = np.asarray(pieces, dtype=np.uint8).reshape(8, 8)
    if 1 in x or 7 in x:
        return (_placement(x),)
    return tuple({_placement(np.rot90(x, k)) for k in range(4)})


def placement_keys(x):
    return [sha256(v).hexdigest() for v in views(x)]


def blocked(work):
    """Protect evaluation positions and four-ply families, including both arenas."""
    v66.guard(work)
    deny = v64_rl.exclusions(work)
    for selection in (True, False):
        lines, families = v66_games.book(work, selection)
        for line, fam in zip(lines, families, strict=True):
            keys = v64_rl.checkpoints(line)
            if sha256(fam).hexdigest() != keys[4]:
                raise ValueError("Opening family mismatch")
            deny.update(keys.values())
    for name, sha in {**PROTECTED, v66.PUZZLES: v66.PIN}.items():
        with np.load(check(work/name, sha)) as data:
            for x in data["pieces" if name == v66.PUZZLES else "x"]:
                deny.update(placement_keys(x))
    for fen in read(check(work/v66.cases.STARTS, v66.cases.SOURCES[v66.cases.STARTS])):
        deny.update(placement_keys(encode_fen(fen)[0]))
    root = work/"v64/queen/data"
    for name, sha in read(check(root/"manifest.json", QUEEN))["files"].items():
        if name.endswith(".json"):
            for row in read(check(root/name, sha)):
                fen = board_at(row["raw"], True).fen() if name == "queens.json" else row["fen"]
                deny.update(placement_keys(encode_fen(fen)[0]))
    for key in finish_positions.protection(work):
        deny.update(placement_keys(np.frombuffer(key, np.uint8)))
    # The mask contains opaque hashes, never the confirmation positions.
    deny.update(row.tobytes().hex() for row in denylist(work, MASK))
    return deny


def eligible(x, deny):
    return deny.isdisjoint(placement_keys(x))


def prior(work):
    """Count previous exposure to three-man placements in all 360 pretraining shards."""
    player = v66.player(work, "180m")
    shards = read(player.with_suffix(".json"))["shards"]
    folder = work/"v66/lessons"
    folder.mkdir(exist_ok=True, parents=True)
    target = folder/"prior.json"
    signature = dict(weights=digest(player), inputs=v64_rl.stamp(shards),
                     family=digest(Path(finish_positions.__file__)))
    if not target.exists():
        seen = set()
        n = 0
        for j, shard in enumerate(shards, 1):
            v66.guard(work)
            with np.load(check(work/"v63/scale-cache"/shard["file"], shard["sha256"])) as data:
                x = data["x"]
            if x.shape != (shard["rows"], 64):
                raise ValueError("Unexpected training shard")
            small = x[np.count_nonzero(x, axis=1) == 3]
            n += len(small)
            seen.update(finish_positions.family(p).hex() for p in small)
            if j % 30 == 0:
                print("Prior", j, len(seen), flush=True)
        if sum(s["rows"] for s in shards) != 180_000_000:
            raise ValueError("Wrong pretraining sample")
        keys = sorted(seen)
        save(target, dict(signature=signature, rows=n, keys=keys, sha256=v64_rl.stamp(keys)))
    cached = read(target)
    if cached["signature"] != signature or v64_rl.stamp(cached["keys"]) != cached["sha256"]:
        raise ValueError("Invalid pretraining mask")
    return {bytes.fromhex(k) for k in cached["keys"]}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=v66.WORK)
    work = p.parse_args().work.resolve()
    print("Excluded keys", len(blocked(work)), flush=True)
    print("Previously seen", len(prior(work)), flush=True)
