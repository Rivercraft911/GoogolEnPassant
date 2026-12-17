"""Compare frozen fp32 checkpoints using identical legal moves and reference lines."""
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np

from .evaluate import predict
from .puzzles import read_puzzles, score
from .puzzle_slices import read_reference, summarize
from ..training.scale_core import ARCH
from ..training.core import digest, labeled


def _measure(logits, policy, scores, legal):
    """Score any move tied for the highest stored evaluation as a hit."""
    z = np.asarray(logits)
    if z.shape != scores.shape or not np.isfinite(z).all():
        raise ValueError("Expected finite policy logits matching the board archive")
    row = np.arange(len(z))
    choice = z.argmax(axis=1)
    if not legal[row, choice].all():
        raise ValueError("A player selected a padded slot")
    hit = scores[row, choice] == scores.max(axis=1)
    loss = mx.logsumexp(logits, axis=1) - (policy * logits).sum(axis=1)
    ce = float(np.asarray(loss).mean(dtype=np.float64))
    if not np.isfinite(ce):
        raise FloatingPointError("Non-finite cross-entropy")
    return dict(n=len(z), hits=int(hit.sum()), accuracy=float(hit.mean()), ce=ce), (choice, hit)


def _paired(reference, candidate):
    before, old = reference
    after, new = candidate
    delta = new.astype(np.int8) - old.astype(np.int8)
    n = len(delta)
    se = 100 * delta.std(ddof=1) / np.sqrt(n) if n > 1 else None
    return dict(changed=int((before != after).sum()), gained=int((delta > 0).sum()),
                lost=int((delta < 0).sum()), delta_pp=float(100 * delta.mean()),
                se_pp=float(se) if se is not None else None)


def evaluate(weights: dict[str, Path], boards: Path, puzzles: Path | None = None,
             ablate: bool = False, reference: Path | None = None) -> dict:
    """Compare weights-only checkpoints. All arms use legal-only CE at evaluation."""
    if not weights or not weights.keys() <= ARCH.keys():
        raise ValueError(f"Choose at least one player from {list(ARCH)}")
    recurrent = {"workspace", "compact", "echo-workspace", "echo-recall"}
    if ablate and not recurrent.intersection(weights):
        raise ValueError("Ablation requires workspace, compact, echo-workspace or echo-recall weights")
    if reference is not None and puzzles is None:
        raise ValueError("A puzzle reference requires a puzzle CSV")
    inputs = labeled(boards)
    legal = np.asarray(inputs[3])
    with np.load(boards, allow_pickle=False) as archive:
        scores = archive["score"]
    hashes = dict(boards=digest(boards), weights={k: digest(v) for k, v in weights.items()})
    lines = released = None
    if puzzles is not None:
        lines = read_puzzles(puzzles)
        hashes["puzzles"] = digest(puzzles)
        if reference is not None:
            released = read_reference(reference, lines)
            hashes["reference"] = digest(reference)

    arms, decisions = {}, {}
    for name, path in weights.items():
        rounds = (2, 0, 1) if ablate and name in recurrent else (None,)
        for count in rounds:
            key = name if count in (None, 2) else f"{name}-{count}"
            player = ARCH[name]() if count is None else ARCH[name](rounds=count)
            player.load_weights(str(path), strict=True)
            if any(w.dtype != mx.float32 for _, w in tree_flatten(player.parameters())):
                raise ValueError(f"Use fp32 master weights for {name}")
            player.eval()
            logits, = predict(player, inputs[:4])
            arms[key], decisions[key] = _measure(logits, inputs[4], scores, legal)
            if lines is not None:
                summary = score(player, lines, return_solved=True)
                summary.update(summarize(lines, summary.pop("solved_flags"), released))
                arms[key]["puzzles"] = summary

    paired = {}
    if "pawn" in decisions:
        paired = {k: _paired(decisions["pawn"], v) for k, v in decisions.items() if k != "pawn"}
    return dict(arms=arms, vs_pawn=paired, sha256=hashes,
                uncertainty="Paired standard errors in percentage points assume independent boards "
                            "and fixed checkpoints. Related games can make them too small. "
                            "They exclude training seed variation.")
