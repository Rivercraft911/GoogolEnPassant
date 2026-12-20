"""Hold every queen lesson fixed while replacing two ordinary rows in each batch."""
import argparse
from hashlib import sha256
from pathlib import Path

import chess
import numpy as np

from benchmarks.data import v64_retention as data
from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.training import finish_replay as replay, v64_queen as train

N = data.N
ARMS = data.ARMS


def inputs(work):
    folder = work / "v64/retention"
    key = read(folder / "collection.json")
    if (key["code"] != digest(Path(data.__file__)) or key["data"] != data.MANIFEST
            or key["rounds"] != list(data.ROUNDS)):
        raise ValueError("Different collection or queen update")
    starts = read(check(folder / "starts.json", key["starts"]))
    chosen = {}
    for seed in train.PARENTS:
        games = folder / f"demonstrations/{seed}"
        pick = read(check(games / "selected.json", key["selections"][str(seed)]))
        manifest = read(check(games / "manifest.json", pick["manifest"]))
        plan = read(check(games / "spec.json", manifest["plan"]))
        if (pick["parent"] != seed or plan["player"]["weights_sha256"] != train.PARENTS[seed][0]
                or plan["genesis"] != key["starts"] or plan["defense"] != data.SEED+1
                or set(pick["rows"]) != set(ARMS)):
            raise ValueError("Different replay source")
        played = []
        for i, stamp in enumerate(manifest["blocks"]):
            played.extend(read(check(games / f"games-{i*data.queen.BLOCK}.json", stamp)))
        if len(played) != len(starts["supply"]):
            raise ValueError("Missing demonstration games")
        seen, groups = set(), set()
        for arm, rows in pick["rows"].items():
            if len(rows) != N:
                raise ValueError("Unequal replay counts")
            for row in rows:
                index = row["game"]
                start, game = starts["supply"][index], played[index]
                if (not 0 <= index < len(played) or index in seen or game["fen"] != start["fen"]
                        or arm != ARMS[int(start["bishop"])]
                        or row not in [dict(**v, game=index) for v in data.candidates(game, start["bishop"])]):
                    raise ValueError("Replay move is missing from the original win")
                seen.add(index)
                groups.add(data.fp.key(chess.Board(row["fen"])))
        if len(groups) != 2*N:
            raise ValueError("Repeated replay placement")
        chosen[seed] = pick["rows"]
    return starts, chosen


def mix(archive, queen, selected, schedule):
    n = len(queen["x"])
    if (not n or n % 4 or len(selected["x"]) != n//2 or len(archive["x"]) < 7*n
            or schedule.shape != (8*n,) or not np.array_equal(np.sort(schedule), np.arange(8*n))
            or not np.array_equal((schedule >= 7*n), np.arange(8*n) % 8 == 7)):
        raise ValueError("Expected four queen lessons and two replay moves per batch of 32")
    slots = schedule.reshape(-1, 32)[:, (0, 16)].ravel()
    mixed = {}
    for k, v in queen.items():
        values = np.concatenate((archive[k][:7*n], v))
        values[slots] = selected[k]
        mixed[k] = values
    if not (mixed["finish"][schedule].reshape(-1, 32).sum(1) == 6).all():
        raise ValueError("Wrong finish targets")
    return mixed


def trial(work):
    data.source.cpu()
    data.guard(work)
    graph, _, _ = data.original(work)
    root = work / "v64/retention"
    _, selections = inputs(work)
    from benchmarks.training import rev2_adapt
    plan = dict(collection=digest(root / "collection.json"), archive=replay.ARCHIVE,
                code={m.__name__: digest(Path(m.__file__)) for m in (train, replay, rev2_adapt)},
                trainer=digest(Path(__file__)), positions=[0, 16], lessons_per_round=N, replays_per_round=N//2)
    save(root / "plan.json", plan)
    base = replay.replay(work / "v61/data/shard00.npz", 16*N)
    for stage in (1, 2):
        folder = work / f"v64/queen/round{stage}"
        spec = read(check(folder / "plan.json", data.ROUNDS[stage-1]))
        if spec["script"] != plan["code"][train.__name__]:
            raise ValueError("Different original trainer")
        begin = 8*N*(stage-1)
        archive = {k: v[begin:begin+7*N] for k, v in base.items()}
        for seed in train.PARENTS:
            rows = read(check(folder / f"{seed}.json", spec["rows"][str(seed)]))
            queen, _ = train.encode(rows)
            order = replay.order(N, train.SEED+1000*stage+seed)
            original = read(train.weights(work, seed, stage, "finish").with_suffix(".json"))
            if sha256(order.tobytes()).hexdigest() != original["order"]:
                raise ValueError("Different update order")
            for arm in ARMS:
                data.guard(work)
                name = train.tag(seed, stage, arm)
                path = train.weights(work, seed, stage, arm)
                receipt = root / f"{name}.json"
                if path.exists() and not receipt.exists():
                    raise ValueError("Model predates its training plan")
                selected = replay.endings(selections[seed][arm][(stage-1)*N//2:stage*N//2])
                mixed = mix(archive, queen, selected, order)
                save(receipt, dict(plan=digest(root / "plan.json"), name=name, order=original["order"],
                                   arrays={k: sha256(v.tobytes()).hexdigest() for k, v in mixed.items()}))
                train.fit(work, spec, seed, arm, mixed, mixed["good"], order)
                model = read(path.with_suffix(".json"))
                if any(model[k] != original[k] for k in ("plan", "script", "steps", "batch", "rate",
                                                          "order", "positions", "archive", "kl_weight")):
                    raise ValueError("Unmatched update")
                save(root / f"{name}-result.json", dict(inputs=digest(receipt), model=digest(path.with_suffix(".json")),
                                                        weights=digest(path)))
    for arm in ARMS:
        for seed in train.PARENTS:
            data.guard(work)
            train.evaluate(work, graph, train.weights(work, seed, 2, arm), train.tag(seed, 2, arm))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if args.execute:
        trial(args.work.resolve())
    else:
        print("Add --execute for eight matched 4,096-row updates and four CPU re-solves.")
