"""Run the preregistered four-round Book pilot after measuring CPU throughput."""
import argparse
from functools import partial
from pathlib import Path
from time import monotonic

import numpy as np

from benchmarks.data.v64_rl import (MODELS, PARENT, RIVALS, SEED, TEMP, WORK, cpu, exclusions,
                                     get_prefixes, guard, load, opening_file, output, pinned,
                                     row_key, stamp, weight)
from benchmarks.data.v64_rl_rollouts import collect, records
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.training.v64_rl import (ARMS, BATCH, LIMIT, LR, ROUNDS, drift, fit, probe_rows,
                                        schedule, select)


def contract(work):
    pilot = output(work) / "pilot/repeat.json"
    row = read(pilot)
    plan = schedule(row["pilot"], row["trial"]["train_s"], row["pilot"]["recheck_s"], row["cold_s"])
    if (plan != row["schedule"] or not row["trial"]["drift"]["kl"] <= LIMIT
            or row["pilot"]["histories"] != stamp(read(pilot.with_name("games-0000.json"))["games"])):
        raise ValueError("Pilot did not justify this run")
    base = Path(__file__).resolve().parents[1]
    sources = ("data/v64_rl.py", "data/v64_rl_rollouts.py", "training/v64_rl.py",
               "training/v64_rl_run.py", "training/rev2_adapt.py")
    return dict(pilot=digest(pilot), prefixes=digest(opening_file(work)), plan=plan,
                blocked=stamp(sorted(exclusions(work))), players=MODELS, training_pool=list(RIVALS),
                arms=list(ARMS), batch=BATCH, rate=LR, temp=TEMP, seed=SEED, rounds=ROUNDS,
                source={s: digest(base / s) for s in sources})


def batch_source(arm, turn):
    if arm not in ARMS or not 1 <= turn <= ROUNDS:
        raise ValueError("Invalid arm or round")
    return "parent" if turn == 1 or arm.startswith("stale") else arm


def model_path(work, arm, turn):
    return output(work) / "run" / f"round-{turn}" / arm / "model.safetensors"


def load_manifest(path):
    record = read(path.with_suffix(".json"))
    pinned(path, record["weights_sha256"])
    return record


def check_identity(record, spec):
    if any(record.get(k) != v for k, v in spec.items()):
        raise ValueError("Mismatched resume state")
    if not record["drift"]["kl"] <= LIMIT:
        raise ValueError("KL drift exceeded stability limit")


def train_arm(work, arm, turn, data, scores, probe, stream, spec, check):
    import mlx.core as mx
    from benchmarks.training.rev2 import fingerprint, load_model
    source = weight(work, PARENT) if turn == 1 else model_path(work, arm, turn-1)
    path = model_path(work, arm, turn)
    path.parent.mkdir(parents=True, exist_ok=True)
    marker = path.with_suffix(".json")
    n = spec["rows"]
    seed = SEED + 100*turn
    spec = dict(**spec, inference="rev2", size="book", variant="echo", params=982214, passes=2,
                seed=6221, arm=arm, previous=load_manifest(source)["weights_sha256"],
                histories=stream, round=turn, optimizer="adam", precision="fp32", device="cpu",
                batch=BATCH, rate=LR, positions=turn*n, mlx=mx.__version__)
    if not marker.exists():
        print("Starting", arm, "round", turn, n, "turns", flush=True)
        net = load_model(source)
        ids = select(data, n, seed)
        result = fit(net, data, scores, n, seed, arm.endswith("shuffled"), check)
        if result["order"] != stamp(ids.tolist()):
            raise ValueError("Different selected turns")
        # Preserve the exact update order for audit against future exclusion lists.
        ledger = path.with_name("moves.npz")
        np.savez(ledger, game=data["game"][ids], ply=data["ply"][ids],
                 hashes=np.asarray([row_key(x) for x in data["x"][ids]], dtype="S64"))
        result["ledger"] = digest(ledger)
        result["drift"] = drift(net, probe, check)
        check()
        net.save_weights(str(path))
        reload_net = load(work, PARENT)
        reload_net.load_weights(str(path), strict=True)
        key = fingerprint(net.parameters())
        if fingerprint(reload_net.parameters()) != key:
            raise ValueError("Checkpoint changed on reload")
        save(marker, {**spec, **result, "weights_sha256": digest(path), "fingerprint": key})
        mx.clear_cache()
    record = load_manifest(path)
    pinned(path.with_name("moves.npz"), record["ledger"])
    check_identity(record, spec)
    print(arm, "round", turn, record["steps"], "steps", round(record["train_s"], 1),
          "s", record["drift"], flush=True)
    return record


def run(work):
    cpu(work)
    import mlx.core as mx
    from benchmarks.training.rev2 import load_model
    check = partial(guard, work)
    root = output(work) / "run"
    root.mkdir(exist_ok=True, parents=True)
    recipe = contract(work)
    save(root / "contract.json", recipe)
    check()
    n = recipe["plan"]["games_per_round"]
    rows = n*recipe["plan"]["rows_per_game"]
    prefixes = get_prefixes(work)[32:32+ROUNDS*n//2]
    if len(prefixes) != ROUNDS*n//2:
        raise ValueError("Unexpected opening count")
    models = {name: load(work, name) for name in RIVALS}
    parent = models[PARENT]
    blocked = exclusions(work)
    start = monotonic()
    probe = None
    for turn in range(1, ROUNDS+1):
        check()
        folder = root / f"round-{turn}"
        lines = prefixes[(turn-1)*n//2:turn*n//2]
        seed = SEED+turn*10
        results = {}
        for generator in dict.fromkeys(batch_source(arm, turn) for arm in ARMS):
            check()
            path = folder / f"games-{generator}"
            if generator == "parent":
                actor, sha = parent, MODELS[PARENT]
            else:
                previous = model_path(work, generator, turn-1)
                actor, sha = load_model(previous), digest(previous)
            histories, seconds = collect(path, actor, models, lines, seed, sha, check)
            data, scores, stats = records(histories, seed, actor, parent, blocked, check)
            stats.update(play_s=seconds, histories=stamp(histories), generator=sha)
            marker = path / "summary.json"
            if marker.exists():
                old = read(marker)
                if dict(stats, replay_and_reference_s=old["replay_and_reference_s"]) != old:
                    raise ValueError("Reconstructed moves or outcomes changed")
            else:
                save(marker, stats)
            if probe is None:
                probe = probe_rows(data)
            print("Verified", turn, generator, stats, flush=True)
            for arm in ARMS:
                if batch_source(arm, turn) != generator:
                    continue
                spec = dict(contract=stamp(recipe), rows=rows, generator=sha)
                results[arm] = train_arm(work, arm, turn, data, scores, probe, stats["histories"],
                                         spec, check)
            del data, actor
            mx.clear_cache()
        if turn == 1:
            for suffix in ("", "-shuffled"):
                if results["online"+suffix]["fingerprint"] != results["stale"+suffix]["fingerprint"]:
                    raise ValueError("First-round identical updates diverged")
        save(folder / "complete.json", {arm: stamp(result) for arm, result in results.items()})
        print("Finished round", turn, round(monotonic()-start), "s elapsed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    run(parser.parse_args().work)
