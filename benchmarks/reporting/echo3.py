"""Check movement in held-out outcome loss, resampling entire opening families."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.data.game_split import split, _opening


def played_and_marginal(wdl, prior, temperature, action, outcome):
    """Compare the actual action with a forecast made before drawing the action."""
    weights = np.asarray(prior, dtype=np.float64) ** (1. / temperature)
    weights /= weights.sum(axis=1, keepdims=True)
    logits = np.asarray(wdl, dtype=np.float64)
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    rows = np.arange(len(action))
    actual = probs[rows, action, outcome]
    average = (weights * probs[rows, :, outcome]).sum(axis=1)
    return -np.log(actual), -np.log(average)


def change(a, b, groups, *, seed=6001, draws=20_000):
    """Bootstrap a decision-weighted mean. Repeated games share their opening."""
    diff = np.asarray(a) - np.asarray(b)
    _, inv = np.unique(groups, return_inverse=True)
    sums, sizes = np.bincount(inv, weights=diff), np.bincount(inv)
    samples = np.random.default_rng(seed).integers(len(sizes), size=(draws, len(sizes)))
    means = sums[samples].sum(axis=1) / sizes[samples].sum(axis=1)
    return dict(delta=float(diff.mean()), ci95=np.quantile(means, [.025, .975]).tolist())


def analyze(play, runs):
    from benchmarks.training.echo3 import ARMS, forward, load_student
    from gep.training.core import digest

    record = json.loads((runs / "summary.json").read_text())
    manifest = json.loads((play / "manifest.json").read_text())
    protocol = record["split"]
    if digest(play / "games.json") != protocol["games_sha256"] or manifest["games_sha256"] != protocol["games_sha256"]:
        raise ValueError("Self-play data changed")
    finished = [g for g in json.loads((play / "games.json").read_text()) if g["result"] != "*"]
    _, games, report = split(finished, holdout=protocol["dev_families"], seed=protocol["seed"])
    if report["dev_keys"] != protocol["dev_keys"]:
        raise ValueError("Development partition changed")
    if digest(runs / "dev.npz") != record["config"]["dev_sha256"]:
        raise ValueError("Development archive changed")
    with np.load(runs / "dev.npz") as archive:
        dev = dict(archive)
    groups = np.array([_opening(g).hex() for g in games])[dev["game"]]
    played, marginal = {}, {}
    for arm in ARMS:
        model, info = load_student(runs / f"{arm}.safetensors")
        if info["weights_sha256"] != record["arms"][arm]["weights_sha256"] or info["arm"] != arm:
            raise ValueError("Unexpected checkpoint")
        wdl = np.concatenate([np.asarray(t) for _, _, t in forward(model, dev, info["batch"])])
        played[arm], marginal[arm] = played_and_marginal(
            wdl, dev["prior"], manifest["temperature"], dev["action"], dev["outcome"])
        with np.load(runs / f"{arm}.npz") as raw:
            np.testing.assert_allclose(played[arm], raw["ce"], rtol=1e-5, atol=2e-6)

    return dict(families=len(np.unique(groups)), rows=len(groups), seed=6001, draws=20_000,
                recurrent_minus={k: change(played["recurrent"], played[k], groups)
                                 for k in ("shuffled", "reset")},
                played_minus_marginal={k: change(played[k], marginal[k], groups) for k in ARMS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("play", "runs", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    results = analyze(args.play, args.runs)
    with args.out.open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
