"""Two rounds of matched CPU updates on failures of frozen Rev 2 Book."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import chess
import numpy as np

from benchmarks.data.queen_distance import board_at
from benchmarks.data.rev2_cache import check
from benchmarks.data.v64_queen import INF, PARENTS, SEED, cpu, guard, load_data, move_ids, parent
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.evaluation.v64_queen_solve import evaluate, load_table

ARMS = ("finish", "distance", "ordinary", "wdl", "subset")


def tag(seed, stage, arm):
    return f"{seed}-r{stage}-{arm}" if stage else f"{seed}-parent"


def weights(work, seed, stage, arm):
    if stage == 0:
        return parent(work, seed)
    return work / "v64/queen/runs" / tag(seed, stage, arm) / "model.safetensors"


def probe(graph, policy, allowed):
    """Count possible one-action recoveries. Count colors separately, even if they agree."""
    color, raw = np.nonzero((policy["a"] >= INF) & (graph["optimal_a"][None] < INF))
    failures = len(raw)
    chosen = policy["action"][color, raw]
    wdl = graph["optimal_d"][chosen] < INF
    children = graph["attack"][raw]
    rescue = policy["d"][color[:, None], children] < INF-1
    repairable = rescue.any(1)
    eligible = repairable & wdl & np.isin(graph["groups"][raw], allowed)
    base = graph["optimal_d"][children]
    shortest = base + 1 == graph["optimal_a"][raw, None]
    different = (shortest != rescue).any(1)
    groups = graph["groups"][raw[eligible]]
    stats = dict(failed=failures, direct_wdl_errors=int((~wdl).sum()),
                 repairable=int(repairable.sum()), delayed_repairable=int((repairable & wdl).sum()),
                 eligible=int(eligible.sum()), eligible_families=len(np.unique(groups)),
                 different=int((eligible & different).sum()),
                 disjoint=int((eligible & ~(shortest & rescue).any(1)).sum()))
    return np.column_stack((color[eligible], raw[eligible])), stats


def pick_families(examples, groups, rng, count):
    """Sample families uniformly, then choose one repairable orientation and color."""
    order = rng.permutation(len(examples))
    _, first = np.unique(groups[examples[order, 1]], return_index=True)
    return examples[order[rng.choice(first, count, replace=False)]]


def lessons(graph, policy, examples, seed, count):
    rng = np.random.default_rng(seed)
    rows = []
    for color, raw in pick_families(examples, graph["groups"], rng, count):
        kids = graph["attack"][raw]
        rank = policy["d"][color, kids]
        target = (rank < INF-1) & (rank < policy["a"][color, raw])
        shortest = graph["optimal_d"][kids] + 1 == graph["optimal_a"][raw]
        good = graph["optimal_d"][kids] < INF
        current = policy["action"][color, raw]
        if not (policy["a"][color, raw] == INF and 0 < target.sum() < good.sum()
                and shortest.any() and (good & (kids == current)).any()
                and not ((target | shortest) & ~good).any()):
            raise ValueError("Uninformative or inconsistent failure")
        subset = np.zeros_like(target)
        subset[rng.choice(np.flatnonzero(good), int(target.sum()), replace=False)] = True
        board = board_at(raw, True)
        if color:
            board = board.mirror()
        ids = move_ids(raw, kids)
        if color:
            ids ^= 56*64+56

        def moves(mask):
            return sorted(chess.Move(*divmod(int(value), 64)).uci() for value in ids[mask])

        rows.append(dict(raw=int(raw), group=int(graph["groups"][raw]), fen=board.fen(),
                         current=moves(kids == current)[0], finish=moves(target), distance=moves(shortest),
                         wdl=moves(good), subset=moves(subset)))
    return rows


def samples(work, graph, stage):
    """Freeze each round's boards before training any arm, without reading held-out scores."""
    root = work / "v64/queen"
    folder = root / f"round{stage}"
    folder.mkdir(exist_ok=True)
    data, probes, hashes = {}, {}, {}
    for seed in PARENTS:
        guard(work)
        excluded = set()
        for i in range(1, stage):
            prior = root / f"round{i}"
            stamp = read(prior / "plan.json")["rows"][str(seed)]
            excluded.update(r["group"] for r in read(check(prior / f"{seed}.json", stamp)))
        allowed = np.setdiff1d(graph["pool"], list(excluded))
        source = root / "solves" / tag(seed, stage-1, "finish")
        policy = load_table(source)
        plan = read(source / "plan.json")
        if plan["player"]["weights_sha256"] != digest(weights(work, seed, stage-1, "finish")):
            raise ValueError("Incorrect source policy")
        hashes[str(seed)] = digest(source / "solve.json")
        examples, stats = probe(graph, policy, allowed)
        probes[str(seed)] = stats
        data[seed] = policy, examples
    count = min(512, min(v["eligible_families"] for v in probes.values()) // 128 * 128)
    if any(10*v["different"] < v["eligible"] for v in probes.values()):
        count = 0
    files = {}
    if count:
        for seed, (policy, examples) in data.items():
            rows = lessons(graph, policy, examples, SEED+100*stage+seed, count)
            file = folder / f"{seed}.json"
            save(file, rows)
            files[str(seed)] = digest(file)
    spec = dict(stage=stage, probes=probes, sources=hashes, count=count, rows=files,
                script=digest(Path(__file__)), data=digest(root / "data/manifest.json"))
    save(folder / "plan.json", spec)
    print("Round", stage, spec, flush=True)
    return spec


def encode(rows):
    from benchmarks.training.finish_replay import endings
    from gep.board import uci_to_idx
    data = endings([dict(row, target=row["finish"]) for row in rows])
    masks = {"finish": data["good"]}
    indices = 64*data["m"][:, :, 0].astype(np.int32) + data["m"][:, :, 1]
    for arm in ("wdl", "distance", "subset"):
        masks[arm] = np.zeros_like(data["good"])
        for i, row in enumerate(rows):
            choice = [uci_to_idx(m, row["fen"].split()[1] == "b") for m in row[arm]]
            masks[arm][i] = data["legal"][i] & np.isin(indices[i], choice)
            if not choice or masks[arm][i].sum() != len(choice):
                raise ValueError("Missing legal lessons")
    if (not np.array_equal(masks["finish"].sum(1), masks["subset"].sum(1))
            or any((m & ~masks["wdl"]).any() for m in masks.values())):
        raise ValueError("Unmatched winning subsets")
    return data, masks


def fit(work, spec, seed, arm, data, good, schedule):
    import mlx.core as mx
    from benchmarks.evaluation.family_eval import load_checkpoint
    from benchmarks.training.finish_replay import ARCHIVE, BATCH, RATE, objective
    from benchmarks.training.rev2_adapt import predict, update
    stop = lambda: guard(work)
    stop()
    stage = spec["stage"]
    net, meta = load_checkpoint(weights(work, seed, stage-1, arm), expected="rev2")
    if net.blocks[0].qkv.weight.dtype != mx.float32 or mx.default_device() != mx.cpu:
        raise RuntimeError("Expected full-precision CPU model")
    root = work / "v64/queen"
    dest = root / "runs" / tag(seed, stage, arm)
    dest.parent.mkdir(exist_ok=True)
    config = dict(inference="rev2", size="book", variant="echo", passes=2, params=982214, seed=seed,
                  parent=meta, arm=arm, stage=stage, positions=meta["seen"]+len(schedule),
                  update_positions=len(schedule), order=hashlib.sha256(schedule.tobytes()).hexdigest(),
                  plan=digest(root / f"round{stage}/plan.json"), archive=ARCHIVE,
                  batch=BATCH, rate=RATE, kl_weight=1., mlx=mx.__version__, device="cpu",
                  script=digest(Path(__file__)))
    if dest.exists():
        record = read(dest / "model.json")
        if any(record.get(k) != v for k, v in config.items()):
            raise ValueError(f"Different experiment at {dest}")
        check(dest / "model.safetensors", record["weights_sha256"])
        return
    prior = predict(net, data, batch=BATCH, check=stop)
    extra = [good, data["policy"], data["finish"], prior]
    info = update(net, data, extra, objective, schedule, batch=BATCH, rate=RATE, check=stop)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage_dir = Path(tmp) / "update"
        stage_dir.mkdir()
        path = stage_dir / "model.safetensors"
        net.save_weights(str(path))
        save(stage_dir / "model.json", dict(**config, **info, weights_sha256=digest(path)))
        load_checkpoint(path, expected="rev2")
        stage_dir.rename(dest)
    print(dest.name, info, flush=True)


def trial(work, first_stage=1):
    cpu()
    from benchmarks.training.finish_replay import order, replay
    guard(work)
    graph = load_data(work)
    for stage in range(first_stage, 3):
        spec = samples(work, graph, stage)
        n = spec["count"]
        if not n:
            print("Prespecified opportunity test failed, stopping.", flush=True)
            return
        offset = 4096*(stage-1)
        archive = {k: v[offset:] for k, v in replay(work / "v61/data/shard00.npz", offset+8*n).items()}
        for seed in PARENTS:
            rows = work / f"v64/queen/round{stage}/{seed}.json"
            synth, masks = encode(read(check(rows, spec["rows"][str(seed)])))
            mixed = {k: np.concatenate((archive[k][:7*n], v)) for k, v in synth.items()}
            schedule = order(n, SEED+1000*stage+seed)
            for arm in ARMS:
                if arm == "ordinary":
                    data, good = archive, archive["good"]
                else:
                    data = mixed
                    good = np.concatenate((archive["good"][:7*n], masks[arm]))
                fit(work, spec, seed, arm, data, good, schedule)
        for arm in ARMS:
            for seed in PARENTS:
                guard(work)
                evaluate(work, graph, weights(work, seed, stage, arm), tag(seed, stage, arm))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.execute:
        trial(args.work)
    else:
        print("Up to 20 fits, each at most 4,096 visits, and 20 full CPU re-solves. Add --execute.")
