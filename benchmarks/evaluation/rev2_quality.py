"""CPU-only V59 move grading for already chosen moves. No play or training here."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
import hashlib
import json
import sqlite3
from threading import Event

import chess
import chess.engine
import numpy as np

from benchmarks.data.rev2_cache import PROTECTED, check
from benchmarks.data.rev2_suites import STOCKFISH
from benchmarks.evaluation import rev2_matches as matches
from benchmarks.reporting.rev2_comparison import paired
from gep.board import encode_fen


DEV = "v59/panel/dev.npz"
MANIFEST = "2d4695dece18625cb176fc66b733ee40b0ba94c15d0535d5de14ee523e82b104"
# Original V59 engine.json, checks.scores_sha256. Optional read-only reuse.
PRIOR = "24116a8b5e5332f40bb3650d9276295c301c5f627817a4daf79ae2621529c30c"
BOARDS, NODES = 8192, 4096
OPTIONS = {"Threads": 1, "Hash": 1, "UCI_ShowWDL": True}
BOOTSTRAP = dict(samples=10_000, seed=5959)


def stamp(value):
    raw = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def panel(work, guard):
    """Rebuild legal slots in the exact order of the full, mover-normalized V59 file."""
    path = check(work / DEV, PROTECTED[DEV])
    manifest = matches.read(check(path.parent / "manifest.json", MANIFEST))
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in ("x", "aux", "fen", "score", "count", "m", "source_row")}
    source = data["source_row"].astype("<i8")
    if (manifest["version"] != "V59" or manifest["python_chess"] != chess.__version__
            or manifest["dev"]["sha256"] != PROTECTED[DEV] or manifest["dev"]["rows"] != BOARDS
            or any(len(a) != BOARDS for a in data.values()) or len(set(source)) != BOARDS
            or hashlib.sha256(source.tobytes()).hexdigest() != manifest["selection_sha256"]):
        raise ValueError("Changed V59 development rows")
    boards, seen = [], set()
    for i, raw in enumerate(data["fen"]):
        if i % 128 == 0:
            guard()
        fen = raw.decode("ascii")
        b = chess.Board(fen)
        x, c, e, flip = encode_fen(fen)
        legal = list(b.legal_moves)
        slots = [(m.from_square, m.to_square) for m in legal]
        if (not b.is_valid() or fen in seen or flip or not np.array_equal(x, data["x"][i])
                or data["aux"][i].tolist() != [c, e] or not slots
                or not int(data["count"][i]) == len(slots) == len(set(slots))
                or not np.array_equal(data["m"][i, :len(slots)], slots)):
            raise ValueError(f"Invalid board or ambiguous move order on V59 row {i}")
        seen.add(fen)
        boards.append((fen, [m.uci() for m in legal]))
    return data, boards


def choices(folder, meta, data):
    """Preserve the exact saved final decisions, including those from a CUDA fit."""
    path = check(folder / "predictions.npz", meta["predictions_sha256"])
    with np.load(path, allow_pickle=False) as z:
        ids, hits = z["pred"], z["hit"]
    if (ids.shape != (BOARDS,) or not np.issubdtype(ids.dtype, np.integer)
            or (ids < 0).any() or (ids >= data["count"]).any()):
        raise ValueError("Invalid saved development move")
    observed = data["score"][np.arange(BOARDS), ids]
    if (not np.array_equal(hits, observed == data["score"].max(1))
            or (observed < 0).sum() != meta["dev"]["unscored"]):
        raise ValueError("Saved moves disagree with training evaluation")
    return ids


def l1_moves(work, cache, boards, guard):
    import mlx.core as mx
    path = check(work / "v23/kilroy/weights.safetensors", matches.L1)
    key = dict(dev=PROTECTED[DEV], weights=matches.L1, mlx=mx.__version__, batch=128, device="cpu")
    dest = cache / "l1-choices.json"
    if not dest.exists():
        player, meta = matches.load(path)
        if meta["weights_sha256"] != matches.L1:
            raise ValueError("Changed L1-long checkpoint")
        ids = []
        for i in range(0, len(boards), key["batch"]):
            guard()
            group = boards[i:i + key["batch"]]
            selected = player([chess.Board(fen) for fen, _ in group])
            ids.extend(legal.index(m.uci()) for (_, legal), m in zip(group, selected, strict=True))
        matches.save(dest, dict(key=key, ids=ids, sha256=stamp([key, ids])))
    record = matches.read(dest)
    ids = record["ids"]
    if (record["key"] != key or record["sha256"] != stamp([key, ids]) or len(ids) != len(boards)
            or any(type(i) != int or not 0 <= i < len(legal) for i, (_, legal) in zip(ids, boards))):
        raise ValueError("Invalid cached L1-long decisions")
    return np.asarray(ids)


def query(engine, fen, uci):
    """V59 forces a single root move and keeps the last unflagged principal variation."""
    root = chess.Board(fen)
    move = root.parse_uci(uci)
    if not move:
        raise ValueError("A null move cannot be graded")
    exact, nodes = None, 0
    with engine.analysis(root, chess.engine.Limit(nodes=NODES), root_moves=[move], game=object()) as stream:
        for info in stream:
            nodes = max(nodes, info.get("nodes", 0))
            if (info.get("wdl") is not None and info.get("pv")
                    and not info.get("lowerbound") and not info.get("upperbound")):
                exact = info
    if exact is None or exact["pv"][0] != move:
        raise ValueError("Missing exact WDL for the chosen move")
    w = exact["wdl"].pov(root.turn)
    return dict(wdl=[w.wins, w.draws, w.losses], points2000=2*w.wins + w.draws,
                depth=exact["depth"], nodes=exact["nodes"], last_nodes=nodes)


def validate(row):
    w, d, loss = row["wdl"]
    if (any(type(n) != int for n in (w, d, loss, row["points2000"], row["depth"], row["nodes"],
                                    row["last_nodes"])) or min(w, d, loss) < 0 or w + d + loss != 1000
            or row["points2000"] != 2*w + d or not 0 < row["nodes"] <= row["last_nodes"]
            or row["depth"] < 1):
        raise ValueError("Invalid Stockfish WDL or search measurements")
    return row["points2000"]


def prior_scores(work, boards, keys):
    """The prior cache uses the same panel, engine, fresh root, limits and options."""
    source = check(work / "v59/engine59.scores.jsonl", PRIOR)
    rows = {}
    with source.open() as stream:
        for line in stream:
            r = json.loads(line)
            i, uci = r["dev_row"], r["uci"]
            key = i, uci
            if key not in keys:
                continue
            if (key in rows or r["fen"] != boards[i][0] or uci not in boards[i][1]
                    or r["engine_sha256"] != STOCKFISH or r["limit"] != NODES
                    or r["dev_sha256"] != PROTECTED[DEV]):
                raise ValueError("Mismatched historical V59 grade")
            validate(r)
            rows[key] = {k: r[k] for k in ("wdl", "points2000", "depth", "nodes", "last_nodes")}
    return rows


def scores(work, cache, boards, keys, guard, *, workers=1, reuse_v59=False):
    """Share immutable (board, move) grades across widths, arms and completed seeds."""
    binary = check(work / "v18/teacher/stockfish/stockfish-macos-universal", STOCKFISH)
    protocol = dict(engine="Stockfish 19", binary=STOCKFISH, nodes=NODES, options=OPTIONS,
                    chess=chess.__version__, dev=PROTECTED[DEV], manifest=MANIFEST,
                    method="Fresh game, forced root, last unflagged PV WDL from mover perspective")
    if workers < 1 or not keys or any(not 0 <= i < len(boards) or uci not in boards[i][1] for i, uci in keys):
        raise ValueError("Expected legal choices and at least one worker")
    identity = stamp(protocol)
    db_path = cache / "moves.sqlite3"
    prior = prior_scores(work, boards, keys) if reuse_v59 else {}
    abort = Event()

    def read_scores(db):
        result = dict(prior)
        for i, uci, text, seal in db.execute("SELECT * FROM grades"):
            key = i, uci
            if key not in keys:
                continue
            row = json.loads(text)
            if seal != stamp([identity, key, row]) or key in prior and row != prior[key]:
                raise ValueError("Changed cached Stockfish grade")
            validate(row)
            result[key] = row
        return result

    def worker(group):
        if not group:
            return
        guard()
        with closing(sqlite3.connect(db_path, timeout=60)) as db, \
                chess.engine.SimpleEngine.popen_uci(str(binary.resolve()), timeout=30) as engine:
            if protocol["engine"] not in engine.id["name"]:
                raise ValueError("Expected Stockfish 19")
            engine.configure(OPTIONS)
            for start in range(0, len(group), 32):
                batch = []
                for key in group[start:start + 32]:
                    if abort.is_set():
                        return
                    guard()
                    i, uci = key
                    row = query(engine, boards[i][0], uci)
                    validate(row)
                    batch.append((i, uci, json.dumps(row), stamp([identity, key, row])))
                with db:
                    db.executemany("INSERT OR IGNORE INTO grades VALUES (?,?,?,?)", batch)
                    for i, uci, _, seal in batch:
                        found = db.execute("SELECT seal FROM grades WHERE i=? AND uci=?", (i, uci)).fetchone()
                        if found != (seal,):
                            raise ValueError("Conflicting grades for the same move")
                if (start + 32) % 512 == 0:
                    print("Worker graded", min(start + 32, len(group)), "/", len(group), flush=True)

    with closing(sqlite3.connect(db_path, timeout=60)) as db:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS protocol(id INTEGER PRIMARY KEY, identity TEXT)")
            db.execute("INSERT OR IGNORE INTO protocol VALUES (1, ?)", (identity,))
            db.execute("CREATE TABLE IF NOT EXISTS grades(i INTEGER, uci TEXT, data TEXT, seal TEXT, "
                       "PRIMARY KEY(i,uci))")
        if db.execute("SELECT identity FROM protocol WHERE id=1").fetchone()[0] != identity:
            raise ValueError("Different cached grading protocol")
        pending = sorted(keys - read_scores(db).keys())
        print(len(keys), "unique grades,", len(pending), "new,", len(prior), "from V59", flush=True)
        if pending:
            n = min(workers, len(pending))
            with ThreadPoolExecutor(n) as pool:
                tasks = [pool.submit(worker, pending[i::n]) for i in range(n)]
                try:
                    for task in as_completed(tasks):
                        task.result()
                finally:
                    abort.set()
        rows = read_scores(db)
    guard()
    if rows.keys() != keys:
        raise ValueError("Missing move grades")
    check(binary, STOCKFISH)
    evidence = dict(protocol=protocol, unique_queries=len(keys), prior_queries=len(prior),
                    prior_sha256=PRIOR if reuse_v59 else None, grades_sha256=stamp(sorted(rows.items())))
    return {k: validate(row) for k, row in rows.items()}, evidence


def relative(a, b, same):
    """Integer units make both inclusive 0.05 thresholds exact."""
    b = np.broadcast_to(b, a.shape)
    diff = a.astype(np.int32) - b.astype(np.int32)
    if np.any(diff[same]):
        raise ValueError("Identical moves have different scores")
    best = np.maximum(a, b)
    return dict(**paired(a / 2000, b / 2000, **BOOTSTRAP), agreement=same.sum(1).tolist(),
                disagreements=(~same).sum(1).tolist(), improves_5pp=(diff >= 100).sum(1).tolist(),
                loses_5pp=(diff <= -100).sum(1).tolist(), best_of_two=float(best.mean() / 2000),
                points_by_seed=(a.mean(1) / 2000).tolist(),
                best_of_two_by_seed=(best.mean(1) / 2000).tolist(),
                oracle_gain_vs_l1=float((best - b).mean() / 2000),
                oracle_gain_vs_student=float((best - a).mean() / 2000))


def run(work, cache, players, guard, **options):
    data, boards = panel(work, guard)
    ids = {"l1": l1_moves(work, cache, boards, guard)}
    for seed, pair in players.items():
        for arm, (folder, meta) in pair.items():
            ids[seed, arm] = choices(folder, meta, data)
    moves = {k: [(i, boards[i][1][j]) for i, j in enumerate(row)] for k, row in ids.items()}
    keys = {key for choices_ in moves.values() for key in choices_}
    grades, evidence = scores(work, cache, boards, keys, guard, **options)
    pts = {k: np.array([grades[m] for m in row], dtype=np.int32) for k, row in moves.items()}
    evidence["l1_weights_sha256"] = matches.L1
    evidence["l1_choices_sha256"] = matches.digest(cache / "l1-choices.json")
    late = np.count_nonzero(data["x"], axis=1) <= 12
    if not late.any() or late.all():
        raise ValueError("Missing material group")
    for name, use in (("all", np.ones(BOARDS, bool)), ("late", late)):
        groups = {}
        result = {}
        for arm in ("candidate", "archive"):
            values = np.array([pts[s, arm][use] for s in players])
            same = np.array([(ids[s, arm] == ids["l1"])[use] for s in players])
            groups[arm] = values / 2000
            result[arm + "_vs_l1"] = relative(values, pts["l1"][use], same)
        result["candidate_vs_archive"] = paired(groups["candidate"], groups["archive"], **BOOTSTRAP)
        evidence[name] = result
    return evidence
