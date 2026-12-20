"""Audit sampled Book actions against saved histories and opaque placement hashes."""
import argparse
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from benchmarks.data.v64_rl import SEED, WORK, cpu, exclusions, guard, output, pinned, row_key, stamp
from benchmarks.data.v64_rl_rollouts import outcome, unpack
from benchmarks.evaluation.rev2_matches import read, save
from benchmarks.training.v64_rl import ARMS, ROUNDS, select, shuffled
from benchmarks.training.v64_rl_run import batch_source, load_manifest, model_path


def matching(mask, hashes):
    """Binary search sorted raw 32-byte SHA-256 digests for each hex-encoded training key."""
    if mask.dtype != np.dtype("V32") or hashes.dtype != np.dtype("S64"):
        raise ValueError("Incorrect placement ledger dtype")
    keys = np.frombuffer(bytes.fromhex(hashes.tobytes().decode("ascii")), dtype="V32")
    if len(keys) != len(hashes):
        raise ValueError("Incorrect number of placement keys")
    pos = np.searchsorted(mask, keys)
    valid = pos < len(mask)
    return int((mask[pos[valid]] == keys[valid]).sum())


def divergence(before, after):
    """Compare paired rollouts generated with the same random stream."""
    changed, rival, different_outcomes = [], 0, 0
    for a, b in zip(before, after, strict=True):
        n = a["opening_plies"]
        if (any(a[k] != b[k] for k in ("opening_plies", "opening", "candidate_white", "rival"))
                or a["line"][:n] != b["line"][:n]):
            raise ValueError("Different color, rival or opening")
        if a["line"] != b["line"]:
            matched = next((i for i, (u, v) in enumerate(zip(a["line"], b["line"])) if u != v), None)
            if matched is None:
                raise ValueError("One line continues a completed game")
            changed.append(matched-n)
            rival += ((matched % 2 == 0) != a["candidate_white"])
            different_outcomes += a["result"] != b["result"]
    return dict(games=len(before), changed=len(changed), opponent_first=rival,
                different_results=different_outcomes, median_plies_before_change=(
                    float(np.median(changed)) if changed else None))


def ledger(work, turn, arm, data, games, mask):
    path = model_path(work, arm, turn)
    row = load_manifest(path)
    ids = select(data, row["rows"], SEED + 100*turn)
    scores = np.array(list(map(outcome, games)))
    if arm.endswith("shuffled"):
        source = shuffled(scores, SEED + 100*turn + 1)
    else:
        source = np.arange(len(games))
    if (row["histories"] != stamp(games) or row["order"] != stamp(ids.tolist())
            or row["outcomes"] != stamp(source.tolist())):
        raise ValueError("Sampling order, games or game-level labels changed")
    with np.load(pinned(path.with_name("moves.npz"), row["ledger"]), allow_pickle=False) as z:
        np.testing.assert_array_equal(z["game"], data["game"][ids])
        np.testing.assert_array_equal(z["ply"], data["ply"][ids])
        keys = np.asarray([row_key(x) for x in data["x"][ids]], dtype="S64")
        np.testing.assert_array_equal(z["hashes"], keys)
        targets = scores[source[z["game"]]]
        if not np.isfinite(targets).all() or targets.mean() != row["target_mean"]:
            raise ValueError("Invalid terminal labels")
        return dict(rows=len(ids), overlap=matching(mask, keys), distinct=len(set(keys)),
                    changed_labels=int((targets != scores[z["game"]]).sum()))


def denylist(work, expected):
    mask_path = pinned(work / "v64/holdout/placements.bin", expected)
    mask = np.memmap(mask_path, mode="r", dtype="V32")
    for i in range(0, len(mask), 65536):
        guard(work)
        chunk = mask[max(0, i-1):i+65536]
        if not np.array_equal(chunk, np.sort(chunk)):
            raise ValueError("Unsorted placement mask")
    return mask


def preflight(work, expected):
    """Reconstruct selected turns concurrently with the worker's full behavior-policy replay."""
    cpu(work)
    mask = denylist(work, expected)
    root = output(work) / "run"
    blocked = exclusions(work)
    plan = read(root / "contract.json")["plan"]
    n = plan["games_per_round"]
    for turn in range(1, ROUNDS+1):
        folder = root / f"round-{turn}"
        for gen in dict.fromkeys(batch_source(a, turn) for a in ARMS):
            path = folder / f"games-{gen}"
            paths = [path / f"games-{i:04d}.json" for i in range(0, n//2, 32)]
            t = monotonic()
            while not paths[-1].exists():
                guard(work)
                if monotonic()-t > 3600:
                    raise TimeoutError("No new rollout batch within one hour")
                sleep(3)
            games = [g for p in paths for g in read(p)["games"]]
            data, _ = unpack(games, SEED+10*turn, blocked, lambda: guard(work))
            ids = select(data, n*plan["rows_per_game"], SEED+100*turn)
            hashes = np.asarray([row_key(x) for x in data["x"][ids]], dtype="S64")
            hits = matching(mask, hashes)
            if hits:
                (output(work) / "STOP").touch()
            report = dict(mask=expected, round=turn, generator=gen, histories=stamp(games),
                          order=stamp(ids.tolist()), rows=len(ids), overlap=hits)
            save(path / "placement-check.json", report)
            print("Placement check", turn, gen, len(ids), "rows", hits, "hits",
                  "before worker verification", not (path / "summary.json").exists(), flush=True)
            if hits:
                raise SystemExit("Overlap. Paused the RL worker for review.")
            del data


def audit(work, expected):
    cpu(work)
    mask = denylist(work, expected)
    blocked, rows = exclusions(work), []
    for turn in range(1, ROUNDS+1):
        root = output(work) / "run" / f"round-{turn}"
        read(root / "complete.json")
        detail = dict(round=turn, players={}, divergence={})
        previous = None
        for gen in dict.fromkeys(batch_source(a, turn) for a in ARMS):
            guard(work)
            chunks = sorted((root / f"games-{gen}").glob("games-*.json"))
            games = [g for part in chunks for g in read(part)["games"]]
            if previous is None:
                previous = games
            else:
                detail["divergence"][gen] = divergence(previous, games)
            data, _ = unpack(games, SEED+10*turn, blocked, lambda: guard(work))
            for arm in ARMS:
                if batch_source(arm, turn) == gen:
                    report = read(root / f"games-{gen}/placement-check.json")
                    row = load_manifest(model_path(work, arm, turn))
                    if (report["mask"] != expected or report["histories"] != row["histories"]
                            or report["order"] != row["order"] or report["generator"] != gen
                            or report["round"] != turn or report["rows"] != row["rows"]):
                        raise ValueError("Placement check does not match trained decisions")
                    detail["players"][arm] = ledger(work, turn, arm, data, games, mask)
            del data
        print(detail, flush=True)
        rows.append(detail)
    players = [p for r in rows for p in r["players"].values()]
    return dict(mask=expected, mask_size=len(mask), rounds=rows,
                visits=sum(p["rows"] for p in players), overlap=sum(p["overlap"] for p in players))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--mask-sha256", required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        preflight(args.work, args.mask_sha256)
        raise SystemExit(0)
    result = audit(args.work, args.mask_sha256)
    save(output(args.work) / "audit.json", result)
    if result["overlap"]:
        raise SystemExit("Holdout overlap detected. Do not qualify this player.")
