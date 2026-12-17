"""Score five frozen players with one shared board encoding per batch.

Read the base checkpoint and the four named subdirectories under --out.
Write aggregate evaluation.json and local per-example flags.npz there.
"""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np

from gep.board import encode_boards, legal_moves
from gep.models.duel import Duel
from gep.models.echo_workspace import EchoWorkspace
from gep.models.backbone import count_params
from gep.evaluation.puzzle_slices import read_reference
from gep.evaluation.puzzles import _decisions, read_puzzles
from gep.evaluation.scale_eval import _measure
from gep.training.core import digest, labeled, save_json


ARMS = ("baseline", "replay", "distill", "flat", "latent")
DECISIONS = 23251
TRUNK = {"piece", "square", "castle", "ep", "blocks", "templates", "norm"}


class _Encoded:
    def features(self, z, aux):
        return z


class CachedWorkspace(_Encoded, EchoWorkspace):
    pass


class CachedDuel(_Encoded, Duel):
    pass


def players(base, folder):
    nets, hashes = {}, {}
    for name in ARMS:
        file = base if name == "baseline" else folder / name / "model.safetensors"
        hashes[name] = digest(file)
        if name != "baseline":
            result = json.loads(file.with_name("result.json").read_text())
            if result["checkpoint"] != hashes[name]:
                raise ValueError(f"Checkpoint hash mismatch for {name}")
            if name in ("replay", "distill") and result.get("start", hashes["baseline"]) != hashes["baseline"]:
                raise ValueError(f"Wrong starting model for {name}")
        compare = name in ("flat", "latent")
        net = CachedDuel() if compare else CachedWorkspace()
        net.load_weights(str(file), strict=True)
        net.eval()
        params = dict(tree_flatten(net.parameters()))
        if count_params(net) * 2 >= 942057 or any(x.dtype != mx.float32 for x in params.values()):
            raise ValueError(f"Unexpected budget or precision for {name}")
        if not all(np.isfinite(np.asarray(v)).all() for v in params.values()):
            raise ValueError(f"Non-finite parameters in {name}")
        if name == "baseline":
            trunk = {k: v for k, v in params.items() if k.split(".")[0] in TRUNK}
        else:
            # The two comparators must also share every original scorer tensor.
            expected = distilled if compare else trunk
            for key, tensor in expected.items():
                if not np.array_equal(params[key], tensor):
                    raise ValueError(f"Unexpected change to {key} in {name}")
        if name == "distill":
            distilled = params
        nets[name] = net
    return nets, hashes


def predictor(nets):
    @mx.compile
    def forward(x, aux, moves, legal):
        z = EchoWorkspace.features(nets["baseline"], x, aux)
        logits = []
        for name in ARMS:
            opts = dict(latent=name == "latent") if name in ("flat", "latent") else {}
            logits.append(nets[name](z, aux, moves, legal, **opts)[0])
        return mx.stack(logits)

    def predict(inputs, batch):
        chunks = []
        for start in range(0, len(inputs[0]), batch):
            values = forward(*(v[start:start + batch] for v in inputs))
            chunks.append(np.asarray(values))
        scores = dict(zip(ARMS, np.concatenate(chunks, axis=1), strict=True))
        legal = np.asarray(inputs[-1])
        row = np.arange(len(legal))
        # Equality with the second logit permits tied alternatives.
        threshold = np.partition(scores["distill"], -2, axis=1)[:, -2]
        for name, z in scores.items():
            idx = z.argmax(axis=1)
            if not np.isfinite(z).all() or not legal[row, idx].all():
                raise ValueError(f"Invalid scores or illegal choice by {name}")
            if name in ("flat", "latent") and (scores["distill"][row, idx] < threshold).any():
                raise ValueError(f"{name} chose outside the distilled top two")
        return scores

    return predict


def pack(lines):
    records = list(_decisions(lines))
    x, aux, flips = encode_boards([row[1] for row in records])
    moves = np.zeros((len(records), 80, 2), dtype=np.int32)
    legal = np.zeros(moves.shape[:2], dtype=bool)
    choices = []
    for i, (record, flip) in enumerate(zip(records, flips, strict=True)):
        candidates = legal_moves(record[1], flip)
        if not 0 < len(candidates) <= 80 or len(set(k for k, _ in candidates)) != len(candidates):
            raise ValueError(f"Unsupported or duplicate legal choices at decision {i}")
        moves[i, :len(candidates)] = [divmod(k, 64) for k, _ in candidates]
        legal[i, :len(candidates)] = True
        choices.append([m for _, m in candidates])
    return [mx.array(v) for v in (x, aux, moves, legal)], records, choices


def grade(records, choices, predictions, total):
    """Check each distinct chosen move once, allowing alternative final mates."""
    outcomes = {name: np.zeros(len(records), dtype=bool) for name in predictions}
    owners = np.array([record[0] for record in records])
    first = np.array([record[3] for record in records])
    if not np.array_equal(owners[first], np.arange(total)):
        raise ValueError("Expected one first choice per puzzle in order")
    for i, (owner, board, expected, _, last) in enumerate(records):
        checks = {}
        for name, indices in predictions.items():
            idx = int(indices[i])
            if idx not in checks:
                played = choices[i][idx]
                correct = played == expected
                if not correct:
                    board.push(played)
                    correct = board.is_checkmate()
                    board.pop()
                    if correct and not last:
                        raise ValueError(f"Unexpected early mate in puzzle {owner}")
                checks[idx] = correct
            outcomes[name][i] = checks[idx]
    flags = {}
    for name, hit in outcomes.items():
        solved = np.ones(total, dtype=bool)
        np.logical_and.at(solved, owners, hit)
        flags[name] = dict(solved=solved, first=hit[first], hit=hit, choice=predictions[name])
    return flags, owners


def paired(old, new, mask, hit="solved", choice=None):
    before, after = old[hit][mask], new[hit][mask]
    delta = after.astype(np.int8) - before.astype(np.int8)
    changed = (old[choice][mask] != new[choice][mask]) if choice else (delta != 0)
    n = len(delta)
    return dict(n=n, changed=int(changed.sum()), gained=int((delta == 1).sum()),
                lost=int((delta == -1).sum()), net=int(delta.sum()),
                se_count=float(delta.std(ddof=1) * np.sqrt(n)) if n > 1 else None)


def aggregate(flags, owners, ratings, released):
    hard = ratings >= 1600
    masks = dict(all=np.ones(len(ratings), dtype=bool), hard=hard, expert=ratings >= 2000,
                 hard_missed_by_released=hard & ~released)
    counts, comparisons = {}, {}
    for name, f in flags.items():
        counts[name] = {key: dict(n=int(mask.sum()), solved=int(f["solved"][mask].sum()),
                                  first=int(f["first"][mask].sum())) for key, mask in masks.items()}
        counts[name]["decisions"] = dict(n=len(owners), hit=int(f["hit"].sum()))
    for ref, old in flags.items():
        comparisons[ref] = {}
        for name, new in flags.items():
            if ref == name:
                continue
            result = {key: paired(old, new, mask) for key, mask in masks.items()}
            result["decisions"] = paired(old, new, masks["all"][owners], "hit", "choice")
            result["hard_decisions"] = paired(old, new, hard[owners], "hit", "choice")
            result["dev"] = paired(old, new, slice(None), "dev_hit", "dev_choice")
            comparisons[ref][name] = result
    return counts, comparisons


def evaluate(base, out, dev, puzzles, reference, batch=128):
    nets, hashes = players(base, out)
    datasets = dict(dev=dev, puzzles=puzzles, reference=reference)
    sha = {name: digest(file) for name, file in datasets.items()}
    lines = read_puzzles(puzzles)
    released = read_reference(reference, lines)
    ratings = np.array([int(p["Rating"]) for p in lines])
    forward = predictor(nets)
    inputs = labeled(dev)
    with np.load(dev, allow_pickle=False) as archive:
        scores = archive["score"]
    print("Scoring development positions", len(scores), flush=True)
    development = forward(inputs[:4], batch)
    arms, choices = {}, {}
    for name, logits in development.items():
        metric, choices[name] = _measure(mx.array(logits), inputs[4], scores, np.asarray(inputs[3]))
        arms[name] = dict(dev=metric, parameters=count_params(nets[name]), checkpoint=hashes[name])
    del development
    print("Encoding puzzle lines", len(lines), flush=True)
    boards, records, moves = pack(lines)
    if len(records) != DECISIONS:
        raise ValueError("Expected 23,251 decisions for the public ChessBench split")
    print("Scoring puzzle decisions", len(records), flush=True)
    picks = {name: z.argmax(axis=1) for name, z in forward(boards, batch).items()}
    flags, owners = grade(records, moves, picks, len(lines))
    arrays = dict(owners=owners, ratings=ratings, released=released)
    for name, f in flags.items():
        f["dev_choice"], f["dev_hit"] = choices[name]
        arrays.update({f"{name}_{key}": v for key, v in f.items()})
        arms[name]["solved_sha256"] = hashlib.sha256(f["solved"].tobytes()).hexdigest()
    counts, comparisons = aggregate(flags, owners, ratings, released)
    for name in arms:
        arms[name]["puzzles"] = counts[name]
        print(name, counts[name]["all"]["solved"], counts[name]["hard"]["solved"],
              arms[name]["dev"]["hits"], flush=True)
    if sha != {name: digest(file) for name, file in datasets.items()}:
        raise ValueError("Inputs changed during scoring")
    tmp = out / "flags.partial.npz"
    np.savez(tmp, **arrays)
    tmp.replace(out / "flags.npz")
    sha["flags"] = digest(out / "flags.npz")
    result = dict(arms=arms, paired=comparisons, sha256=sha, batch=batch,
                  protocol="Full lines, 1600+ hard, 2000+ expert. paired[reference][candidate] "
                           "measures candidate minus reference. Decision counts include later "
                           "prescribed turns after misses. SEs assume independent items, fixed weights.")
    save_json(out / "evaluation.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "out", "dev", "puzzles", "reference"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.batch <= 256:
        parser.error("Choose a batch of 1 to 256")
    mx.set_default_device(mx.cpu if args.cpu else mx.gpu)
    mx.set_cache_limit(384 * 2**20)
    evaluate(args.base, args.out, args.dev, args.puzzles, args.reference, args.batch)


if __name__ == "__main__":
    main()
