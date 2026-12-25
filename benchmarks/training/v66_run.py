"""Bounded local RL pilot. Time spent in the pilot, fits and grading shares one deadline."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
from time import monotonic, time

import chess
import mlx.core as mx
import numpy as np

from benchmarks.data import v64_rl as base, v66_exclusions as masks, v66_rollouts as play
from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import v66, v66_games
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.training import rev2, v64_rl as old, v66_rl as learn

SECONDS = 8 * 3600


def root(work):
    return work/"v66/rl"


def model_path(work, arm, turn):
    if arm not in play.ARMS or not 0 <= turn <= learn.ROUNDS:
        raise ValueError("Invalid player or round")
    if not turn:
        return v66.player(work, "180m")
    return root(work)/"run"/f"round-{turn}"/arm/"model.safetensors"


def frozen(work):
    """No learner may start before the frozen screens and inventory are complete."""
    screen = work/"v66/screen"
    inputs = {}
    for name in v66.PLAYERS:
        path = screen/name/"summary.json"
        result = read(path)
        if (result["player"] != v66.identity(v66.player(work, name))
                or result["sweep"] != digest(work/f"v66/sweep/{name}/summary.json")
                or len(result["endings"]) != 4):
            raise ValueError("Changed frozen evaluation")
        inputs[name] = digest(path)
    lesson = work/"v66/lessons"
    for name in ("queen", "pawns", "finishes"):
        path = lesson/(name+".json")
        if read(path)["spec"] != digest(lesson/"spec.json"):
            raise ValueError("Incomplete lesson inventory")
        inputs[name] = digest(path)
    study = read(screen/"180m/summary.json")
    high = read(work/"v66/sweep/180m/summary.json")["longer"]
    depths = v66_games.choose_depths(study["scores"], high)
    if any(study[k] != v for k, v in depths.items()):
        raise ValueError("Inconsistent depth selection")
    return dict(**depths, inputs=inputs)


def contract(work):
    code = [Path(__file__), *(Path(m.__file__) for m in (learn, play, masks, base, old, play.old, v66))]
    return dict(**frozen(work), code={str(p.parent.name+"/"+p.name): digest(p) for p in code},
                budget_s=SECONDS, rounds=learn.ROUNDS, arms=list(play.ARMS), rivals=list(play.RIVALS),
                seed=play.SEED, lr=learn.LR, batch=learn.BATCH, device="cpu", temperature=base.TEMP,
                cap=base.CAP, kl_limit=old.LIMIT, mlx=mx.__version__, numpy=np.__version__, chess=chess.__version__)


class Budget:
    def __init__(self, work, start):
        self.work = work
        self.deadline = start + SECONDS
        self.monotonic_end = monotonic() + self.deadline - time()

    def left(self):
        return min(self.deadline-time(), self.monotonic_end-monotonic())

    def __call__(self):
        v66.guard(self.work)
        base.guard(self.work)
        if self.left() < 10:
            raise TimeoutError("RL and grading budget exhausted")


@contextmanager
def session(work, *, start=False):
    """Wall time includes downtime and cannot be reset by a retry."""
    v66.guard(work)
    base.guard(work)
    folder = root(work)
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder/"clock.json"
    if start and not marker.exists():
        save(marker, dict(start=time(), budget_s=SECONDS))
    clock = read(marker)
    if clock["budget_s"] != SECONDS or clock["start"] > time():
        raise ValueError("Invalid budget clock")
    budget = Budget(work, clock["start"])
    budget()

    def timed_out(*args):
        raise TimeoutError("Reached the RL deadline")

    previous = signal.signal(signal.SIGALRM, timed_out)
    signal.setitimer(signal.ITIMER_REAL, budget.left()-2)
    try:
        plan = contract(work)
        plan.update(clock=digest(marker))
        if start:
            save(folder/"contract.json", plan)
        if plan != read(folder/"contract.json"):
            raise ValueError("Inputs or training protocol changed")
        yield plan, budget
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def sample(work, folder, arm, turn, lines, high, rivals, deny, stop):
    """Same random quantiles and depth template across all three arms."""
    seed = play.SEED + turn*100
    template = play.assignment(2*len(lines), high, seed+1)
    depths = np.full_like(template, 2) if arm == "control" else template.copy()
    source = model_path(work, arm, max(0, turn-1))
    actors = {int(d): (rivals["180m"] if turn <= 1 and d == 2 else v66.at_depth(source, int(d)))
              for d in np.unique(depths)}
    # Share identical first-round games, but time both pilot collections separately.
    stream = "reasoning" if turn == 1 and arm == "placebo" else arm
    games, times = play.collect(folder/("games-"+stream), actors, rivals, lines, seed+2, depths,
                                digest(source), stop)
    data, scores, stats = play.records(games, seed+2, actors, rivals["180m"], deny, stop)
    stats.update(**times, eligible_per_game=learn.eligible_per_game(data, template))
    return data, scores, template, depths, stats


def probe(data, size):
    ids = old.select(data, size, play.SEED+95)
    return {k: data[k][ids] for k in (*learn.FIELDS, "prior")}


def fit(source, sample, probe, n, turn, arm, stop):
    """Always update a fresh copy. Only terminal outcomes are shuffled."""
    data, scores, template, depths, stats = sample
    net = v66.at_depth(source, 2)
    result, ledger = learn.fit(net, data, scores, template, depths, n, play.SEED+100*turn+3,
                               arm == "placebo", stop)
    t = monotonic()
    drift = old.drift(net, probe, stop)
    if not np.isfinite(drift["kl"]) or drift["kl"] > old.LIMIT:
        raise ValueError(f"Unstable two-pass policy {drift}")
    stop()
    result.update(drift=drift, drift_s=monotonic()-t, **stats)
    print(arm, turn, "steps", result["steps"], "train", round(result["train_s"], 2),
          "s, drift", drift, flush=True)
    return net, result, ledger


def pilot(work, plan, rivals, deny, stop):
    folder = root(work)/"pilot"
    folder.mkdir(exist_ok=True)
    path = folder/"schedule.json"
    lines = play.opening_plan(folder/"openings.json", rivals["180m"], deny, 32, play.SEED+4, stop)
    if not path.exists():
        samples = {arm: sample(work, folder, arm, 0, lines, plan["high"], rivals, deny, stop)
                   for arm in play.ARMS}
        if samples["reasoning"][-1]["histories"] != samples["placebo"][-1]["histories"]:
            raise ValueError("Identical pilot streams failed to reproduce")
        minimum = min(min(s[-1]["eligible_per_game"]) for s in samples.values())
        n = learn.quota(minimum)
        fixed = probe(samples["control"][0], 512)
        trials = {}
        for arm in play.ARMS:
            if len(np.unique(samples[arm][1][np.isfinite(samples[arm][1])])) < 2:
                raise ValueError("Insufficient pilot reward diversity")
            _, trials[arm], _ = fit(v66.player(work, "180m"), samples[arm], fixed, n, 0, arm, stop)
            mx.clear_cache()
        schedule = learn.schedule(trials, stop.left())
        save(path, dict(schedule=schedule, pilot=trials, openings=base.stamp(lines),
                        contract=digest(root(work)/"contract.json")))
    result = read(path)
    schedule = result["schedule"]
    if (result["openings"] != base.stamp(lines) or result["contract"] != digest(root(work)/"contract.json")
            or schedule != learn.schedule(result["pilot"], schedule["remaining_s"])):
        raise ValueError("Invalid trial schedule")
    print("Schedule", schedule, flush=True)
    blocked = {v for line in lines for v in base.checkpoints(line).values()}
    return schedule, blocked


def store(path, net, result, ledger, data, metadata):
    """Commit the model, exact selected actions and provenance as one complete directory."""
    with TemporaryDirectory(dir=path.parent.parent) as tmp:
        stage = Path(tmp)/"player"
        stage.mkdir()
        ids = np.array(ledger["order"])
        audit = stage/"actions.npz"
        np.savez(audit, **ledger, game=data["game"][ids], ply=data["ply"][ids],
                 hashes=np.array([base.row_key(x) for x in data["x"][ids]], "S64"))
        weights = stage/path.name
        net.save_weights(str(weights))
        record = dict(**metadata, **result, ledger=digest(audit), weights_sha256=digest(weights),
                      fingerprint=rev2.fingerprint(net.parameters()))
        save(weights.with_suffix(".json"), record)
        if rev2.fingerprint(rev2.load_model(weights).parameters()) != record["fingerprint"]:
            raise ValueError("Changed checkpoint after reloading")
        stage.rename(path.parent)


def verify(path, metadata):
    info = read(path.with_suffix(".json"))
    if (any(info.get(k) != v for k, v in metadata.items()) or info["weights_sha256"] != digest(path)
            or not info["drift"]["kl"] <= old.LIMIT or info["completed"] < info["games"]*.9
            or info["ledger"] != digest(path.with_name("actions.npz"))
            or info["steps"] * learn.BATCH != info["rows"] or info["rows"] != info["rl_decisions"]//info["round"]):
        raise ValueError("Checkpoint integrity or stability failure")
    return info


def train(work, plan, fixed, rivals, deny, stop):
    games, n = fixed["games"], fixed["quota"]
    run = root(work)/"run"
    run.mkdir(exist_ok=True)
    starts = play.opening_plan(run/"openings.json", rivals["180m"], deny, learn.ROUNDS*games//2,
                               play.SEED+5, stop)
    ledger = {}
    manifest = digest(root(work)/"pilot/schedule.json")
    for turn in range(1, learn.ROUNDS+1):
        folder = run/f"round-{turn}"
        folder.mkdir(exist_ok=True)
        lines = starts[(turn-1)*games//2:turn*games//2]
        reports = {}
        for arm in play.ARMS:
            stop()
            source = model_path(work, arm, turn-1)
            path = model_path(work, arm, turn)
            params = dict(inference="rev2", size="book", variant="echo", passes=2, params=982214,
                          positions=180_000_000, seed=6411, previous=digest(source), round=turn, arm=arm,
                          schedule=manifest, openings=base.stamp(lines), rl_decisions=n*games*turn,
                          training_depths=[2] if arm == "control" else [2, 3, plan["high"]],
                          batch=learn.BATCH, rate=learn.LR, optimizer="adam", precision="fp32", device="cpu")
            fixed_file = run/"probe.npz"
            if not path.exists():
                print("Collecting", arm, turn, "time left", round(stop.left()), "s", flush=True)
                batch = sample(work, folder, arm, turn, lines, plan["high"], rivals, deny, stop)
                if turn == 1 and arm == "control":
                    np.savez(fixed_file, **probe(batch[0], 1024))
                    save(run/"probe.json", dict(sha=digest(fixed_file)))
                with np.load(check(fixed_file, read(run/"probe.json")["sha"])) as sample_file:
                    test = dict(sample_file)
                net, result, decisions = fit(source, batch, test, n, turn, arm, stop)
                store(path, net, result, decisions, batch[0], params)
                del batch, net
                mx.clear_cache()
            reports[arm] = verify(path, params)
        if turn == 1 and reports["reasoning"]["histories"] != reports["placebo"]["histories"]:
            raise ValueError("Different first-round trajectories")
        ledger[str(turn)] = {a: digest(model_path(work, a, turn).with_suffix(".json")) for a in play.ARMS}
        save(folder/"complete.json", ledger[str(turn)])
        print("Completed round", turn, "remaining", round(stop.left()), "s", flush=True)
    stop()
    path = run/"complete.json"
    if not path.exists():
        save(path, dict(rounds=ledger, schedule=manifest, elapsed_s=SECONDS-stop.left()))
    if read(path)["rounds"] != ledger:
        raise ValueError("Different completed run")


def main(work):
    v66_games.cpu()
    with session(work, start=True) as (plan, stop):
        print("RL and grading deadline", stop.deadline, "primary", plan["primary"], "H", plan["high"],
              flush=True)
        deny = masks.blocked(work)
        rivals = {k: v66.at_depth(v66.player(work, k), 2) for k in play.RIVALS}
        fixed, pilot_keys = pilot(work, plan, rivals, deny, stop)
        deny.update(pilot_keys)
        train(work, plan, fixed, rivals, deny, stop)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=v66.WORK)
    main(p.parse_args().work.resolve())
