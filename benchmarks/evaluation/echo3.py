"""Compare greedy Echo 3 policies and their parent against Book on reserved openings."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.data.game_split import _opening
from benchmarks.selfplay import trajectory_arena as arena


def check_play(manifest, parent, hashes, games, openings):
    if manifest["parent"] != parent or any(manifest[k] != v for k, v in hashes.items()):
        raise ValueError("Self-play parent or data digest mismatch")
    if len(games) != manifest["sampled_games"] or len(openings) != manifest["reserved_openings"]:
        raise ValueError("Self-play or opening count mismatch")
    arena.summarize(games)
    used = {_opening(g) for g in games}
    held = {_opening(dict(line=line, opening_plies=len(line))) for line in openings}
    if not held or len(held) != len(openings) or held & used:
        raise ValueError("Expected distinct reserved opening families disjoint from self-play")


def check_student(info, name, parent, hashes):
    if (info["arm"] != name or info["parent_sha256"] != parent["weights_sha256"]
            or info["games_sha256"] != hashes["games_sha256"]):
        raise ValueError(f"Wrong arm, parent or training games for {name}")


def _pair_scores(games):
    scores = np.zeros(len(games) // 2)
    for g in games:
        result = g["result"]
        score = .5 if result == "1/2-1/2" else float((result == "1-0") == g["candidate_white"])
        scores[g["opening"]] += score / 2
    return scores


def paired(parent, student):
    """Resample the within-opening change, keeping both colors and policies together."""
    before, after = arena.summarize(parent), arena.summarize(student)

    def starts(games):
        return {g["opening"]: g["line"][:g["opening_plies"]] for g in games}

    if starts(parent) != starts(student):
        raise ValueError("Unmatched parent and student openings")
    change = interval = None
    if not before["incomplete"] and not after["incomplete"]:
        delta = _pair_scores(student) - _pair_scores(parent)
        change = float(delta.mean())
        if len(delta) >= 32:
            rng = np.random.default_rng(after["bootstrap_seed"])
            draws = rng.integers(len(delta), size=(after["bootstrap_replicates"], len(delta)))
            interval = np.quantile(delta[draws].mean(1), [.025, .975]).tolist()
    return dict(delta_score=change, delta_paired_bootstrap_95pct=interval)


def matches(parent, opponent, play, runs, out, *, cap=320):
    from benchmarks.evaluation.family_eval import load_checkpoint
    from benchmarks.selfplay.echo3 import policy
    from benchmarks.selfplay.half_arena import choices
    from benchmarks.training.echo3 import ARMS, load_student
    from gep.training.core import digest, save_json

    if out.exists():
        raise FileExistsError(out)
    base, source = load_checkpoint(parent, expected="echo")
    book, rival = load_checkpoint(opponent, expected="book_echo")
    manifest = json.loads((play / "manifest.json").read_text())
    openings = json.loads((play / "openings.json").read_text())
    hashes = {f"{k}_sha256": digest(play / f"{k}.json") for k in ("games", "openings")}
    check_play(manifest, source, hashes, json.loads((play / "games.json").read_text()), openings)

    def greedy(net):
        return lambda boards: list(choices(net, boards))

    policies = {"parent": greedy(base)}
    weights = {"parent": source}
    training = None
    for name in ARMS:
        path = runs / f"{name}.safetensors"
        net, info = load_student(path)
        check_student(info, name, source, hashes)
        config = {k: info[k] for k in ("initial_sha256", "order_sha256", "train_sha256", "dev_sha256",
                                       "params", "seed", "batch", "rate")}
        config["steps"] = info["fit"]["steps"]
        if training is not None and config != training:
            raise ValueError(f"Unmatched training configuration for {name}")
        training = config
        policies[name] = policy(net)
        weights[name] = dict(weights_sha256=info["weights_sha256"],
                             metadata_sha256=digest(path.with_suffix(".json")))

    out.mkdir(parents=True)
    report = dict(device="cpu", cap=cap, opponent=rival, checkpoints=weights, training=training,
                  manifest_sha256=digest(play / "manifest.json"), **hashes, matches={})
    for name, choose in policies.items():
        print(f"Playing {name} against Book on {len(openings)} openings", flush=True)
        games = arena.play((choose, greedy(book)), openings, cap=cap)
        path = out / f"{name}.json"
        save_json(path, games)
        stats = arena.summarize(games)
        if name == "parent":
            reference = games
        else:
            stats.update(paired(reference, games))
        report["matches"][name] = dict(**stats, games_sha256=digest(path))
        print(name, json.dumps(stats), flush=True)
    save_json(out / "summary.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "opponent", "play", "runs", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--cap", type=int, default=320, help="Maximum plies after each opening")
    args = parser.parse_args(argv)
    import mlx.core as mx
    with mx.stream(mx.cpu):
        matches(**vars(args))


if __name__ == "__main__":
    main()
