"""Draw one fresh standard-chess decision per game for the teacher check only."""

import argparse
from collections import Counter
from pathlib import Path

import chess
import numpy as np

from benchmarks.data.rev2_bundle import BOOKS
from benchmarks.data.rev2_cache import blocked, check
from benchmarks.data.rev2_openings import placement, previous, views
from benchmarks.data.rev2_sprint import MANIFEST, SUITES, keys
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.selfplay.rev2_pairs import exclusions, sources


SEED = 630189
RELEASE = "e8350fd38ca6ab681b063b73d93a79d203831cb43d241a40d3c8849853476392"
PER_GROUP = 1024


def forbidden(work):
    # Work only with protection masks and the unsealed development books.
    deny = blocked(work)
    prefixes, roots, _ = previous(work)
    deny.update(prefixes | roots)
    for subdir, stamp, kind in (("v61/suites", SUITES, "suites"), ("v62/openings", BOOKS, "books")):
        path = work / subdir
        for name, item in read(check(path / "manifest.json", stamp))[kind].items():
            for line in read(check(path / (name + ".json"), item["sha256"])):
                deny.update(keys(line))
    deny.update(exclusions([work / f"v61/data/{name}/pairs.npz" for name in ("pairtrain", "pairdev")], []))
    return deny


def select(rows, training, n=PER_GROUP):
    used, games, kept = set(), set(), []
    counts = [0, 0]
    for item in rows:
        board = chess.Board()
        line = item["line"]
        if item["game"] in games or len(line) < 10:
            raise ValueError("Duplicate game or short history")
        games.add(item["game"])
        for i, move in enumerate(line, 1):
            if not board.push_uci(move):
                raise ValueError("Null move")
            if i == 10:
                branch = placement(board)
        root = placement(board)
        if board.outcome(claim_draw=True) or board.legal_moves.count() < 2:
            raise ValueError("Expected a live choice")
        late = int(board.occupied.bit_count() <= 12)
        if (counts[late] == n or {branch, root} & used or root in training
                or any(m.promotion for m in board.legal_moves)):
            continue
        used.update((branch, root))
        counts[late] += 1
        kept.append(dict(**item, late=bool(late)))
    if counts != [n, n]:
        raise ValueError(f"Insufficient unique positions after screening {counts}")
    return kept


def make(work, out, parent, guard):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    from benchmarks.evaluation.family_eval import load_checkpoint

    def predict(data):
        logits, v, _ = net(*(mx.array(data[k]) for k in ("x", "aux", "m", "legal")))
        return np.asarray(logits), np.asarray(mx.sigmoid(v))

    guard()
    net, meta = load_checkpoint(check(parent, RELEASE), expected="echo")
    deny = forbidden(work)
    used, candidates = set(), []
    counts = Counter()
    reserve = PER_GROUP + 256
    need = [reserve, reserve]
    out.mkdir(parents=True, exist_ok=True)
    spec = dict(seed=SEED, player=meta, manifest=MANIFEST, reserve=reserve,
                excluded=digest_keys(deny), sampler=digest(Path(__file__)), batch=256)
    save(out / "source.json", spec)
    ref = digest(out / "source.json")
    for index in range(100):
        guard()
        file = out / f"batch-{index:03d}.json"
        start = index * spec["batch"]
        if not file.exists():
            stats = Counter()
            roots = sources(predict, range(start, start + spec["batch"]), SEED,
                            deny, used.copy(), need.copy(), stats)
            rows = [dict(game=r.game, line=[m.uci() for m in r.board.move_stack]) for r in roots]
            save(file, dict(start=start, source=ref, rows=rows, counts=dict(stats)))
        batch = read(file)
        if batch["source"] != ref or batch["start"] != start:
            raise ValueError("Different source games")
        counts.update(batch["counts"])
        for row in batch["rows"]:
            b = chess.Board()
            for i, uci in enumerate(row["line"], 1):
                if not b.push_uci(uci):
                    raise ValueError("Null move in history")
                if i == 10:
                    branch = placement(b)
            key = placement(b)
            if key in used or key in deny or branch in used or branch in deny:
                raise ValueError("Duplicate or protected decision")
            used.update((key, branch))
            need[int(b.occupied.bit_count() <= 12)] -= 1
        candidates.extend(batch["rows"])
        print(index, "retained", len(candidates), "need", need, flush=True)
        if need == [0, 0]:
            break
    else:
        raise ValueError("Too few complete games")
    lookup = {v: p for item in candidates for p in [keys(item["line"])[2]] for v in views(p)}
    training = set()
    data = work / "v61/data"
    for item in read(check(data / "manifest20.json", MANIFEST))["shards"]:
        guard()
        with np.load(check(data / item["file"], item["sha256"])) as z:
            training.update(lookup.get(x.tobytes()) for x in z["x"])
    training.discard(None)
    chosen = select(candidates, training)
    save(out / "panel.json", dict(source=ref, train_hits=len(training), counts=dict(counts), rows=chosen))
    print(len(chosen), digest(out / "panel.json"), flush=True)


def digest_keys(keys):
    import hashlib
    return hashlib.sha256(b"".join(sorted(keys))).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "out", "parent"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()

    def guard():
        if any(p.exists() for p in (args.out / "STOP", args.work / "v63/control/STOP",
                                     args.work / "v62/control/STOP", args.work / "v27/control/STOP")):
            raise InterruptedError("Teacher panel stop requested")
    make(args.work, args.out, args.parent, guard)


if __name__ == "__main__":
    main()
