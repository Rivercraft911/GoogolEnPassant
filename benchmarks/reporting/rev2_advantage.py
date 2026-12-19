"""Measure two fixed baselines on the existing Blunder continuations. No training."""

import argparse
from collections import Counter
from pathlib import Path

import chess
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting.rev2_repeatability import RESAMPLES, SOURCE
from benchmarks.selfplay import rev2_pairs as pairs, rev2_question as q

PLIES = (2, 10, 30)
SEED, DRAW, TEMPERATURE = 624022, 624012, .65


def errors(logits, value, action, result, draws):
    """Squared errors and squared gradients with respect to temperature-scaled logits."""
    n = len(logits)
    if (not n or logits.ndim != 2 or any(x.shape != (n,) for x in (value, action, result, draws))
            or not np.isin(result, [0., .5, 1.]).all() or not np.isfinite(value).all()
            or (value < 0).any() or (value > 1).any() or (action < 0).any()
            or action.max() >= logits.shape[1] or not np.isfinite(logits[np.arange(n), action]).all()
            or (np.isfinite(logits).sum(1) < 2).any() or not np.isfinite(draws).all()
            or (draws < 0).any() or (draws >= 1).any()):
        raise ValueError("Expected an eligible decision and a terminal reward")
    w = np.exp((logits-logits.max(1, keepdims=True))/TEMPERATURE)
    p = w / w.sum(1, keepdims=True)
    if not np.isfinite(p).all():
        raise ValueError("Invalid move probabilities")
    chosen = p[np.arange(n), action]
    # Different CPU batch shapes can move a draw across a CDF boundary. Report every such draw.
    sampled = pairs.sample(logits, draws, TEMPERATURE)
    high = p.cumsum(1)[np.arange(n), action]
    distance = np.maximum(high-chosen-draws, draws-high)
    if (distance > 1e-5).any():
        raise ValueError("The stored choice falls outside its sampling interval")
    p[np.arange(n), action] -= 1
    weights = np.square(p).sum(1)
    mixed = (result-value)**2
    fixed = (result-.5)**2
    return np.stack([fixed, mixed, weights*fixed, weights*mixed], axis=1), int((sampled != action).sum())


def decisions(case, played, totals):
    """Only the original mover acts at these offsets. The forced proposal itself never enters."""
    if case["game"] != played["game"] or "omitted" in played:
        raise ValueError("Missing retained continuation")
    root = q.history(case)
    for move, rival in np.ndindex(2, 2):
        line = played["branches"][move][rival]
        moves = line["moves"]
        if not moves or moves[0] != case["moves"][move]:
            raise ValueError("First move mismatch")
        winner = {"1-0": chess.WHITE, "0-1": chess.BLACK, "1/2-1/2": None}[line["result"]]
        point = .5 if winner is None else float(winner == root.turn)
        if point != played["points"][move][rival]:
            raise ValueError("Wrong side for final score")
        random = pairs.rng(DRAW, case["game"], 3+rival).random(pairs.CAP-1)
        board, start = root.copy(stack=False), 0
        for index, ply in enumerate(PLIES):
            if len(moves) <= ply:
                totals["finished"] += 1
                continue
            for uci in moves[start:ply]:
                board.push_uci(uci)
            start = ply
            if board.turn != root.turn:
                raise ValueError("Expected the sampled student turn")
            if board.legal_moves.count() < 2:
                totals["forced"] += 1
                continue
            yield index, board.copy(stack=False), moves[ply], point, random[ply-1]


def evaluate(records, policy, totals):
    data, rows = pairs.inputs([r[2] for r in records])
    logits, values = pairs.evaluate(policy, data)
    active = data["legal"].sum(1) > 1
    totals["forced"] += int((~active).sum())
    if not active.any():
        return
    ids = np.flatnonzero(active)
    selected = np.array([[m.uci() for _, m in rows[i]].index(records[i][3]) for i in ids])
    rewards = np.array([records[i][4] for i in ids])
    draws = np.array([records[i][5] for i in ids])
    measurements, changed = errors(logits[active], values.reshape(-1)[active], selected, rewards, draws)
    totals.update(scored=len(ids), replay_differences=changed)
    for i, row in zip(ids, measurements, strict=True):
        yield records[i][0], records[i][1], row


def ratios(sums):
    if not np.isfinite(sums).all() or (sums < 0).any() or (sums[..., [0, 2, 4]] <= 0).any():
        raise ValueError("Missing scores or reference variation")
    return 1 - sums[..., [2, 4]] / sums[..., [1, 3]]


def summarize(rows, late, guard, *, draws=RESAMPLES):
    """Each source game contributes up to four branches and three eligible turns per branch."""
    n = len(rows)
    if (not n or rows.shape != (n, len(PLIES), 5) or late.shape != (n,) or late.dtype != bool
            or late.sum()*2 != n or (rows[:, :, 0] > 4).any() or draws < 2):
        raise ValueError("Expected complete, stratified source games")
    data = np.concatenate((rows, rows.sum(1, keepdims=True)), axis=1)
    replica = np.zeros((draws, len(PLIES)+1, 5))
    rng = np.random.default_rng(SEED)
    for group in (data[late], data[~late]):
        for start in range(0, draws, 128):
            guard()
            batch = replica[start:start+128]
            choice = rng.integers(len(group), size=(len(batch), len(group)))
            counts = np.stack([np.bincount(ids, minlength=len(group)) for ids in choice])
            batch += np.einsum("bg,ghd->bhd", counts, group)
    sums = data.sum(0)
    reductions = ratios(sums)
    simulated = ratios(replica)
    result = {}
    for i, label in enumerate((*map(str, PLIES), "all")):
        stats = dict(decisions=int(sums[i, 0]), sources=int((data[:, i, 0] > 0).sum()))
        for j, name in enumerate(("prediction", "gradient")):
            stats[name] = dict(constant=float(sums[i, 2*j+1]/sums[i, 0]),
                               value=float(sums[i, 2*j+2]/sums[i, 0]), reduction=float(reductions[i, j]),
                               ci95=np.quantile(simulated[:, i, j], [.025, .975]).tolist())
        result[label] = stats
    return result


def run(work):
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    root = work/"v63/question"

    def guard():
        if any((work/p/"STOP").exists() for p in ("v63/control", "v63/question", "v27/control")):
            raise InterruptedError("Baseline check stopped")

    guard()
    source = read(check(root/"outcomes.json", SOURCE))
    selection = read(check(root/"selection.json", source["source"]))
    cases = read(check(root/"cases.json", selection["cases"]))
    with np.load(check(root/"outcomes.npz", source["sha256"]), allow_pickle=False) as inputs:
        ids = {int(game): i for i, game in enumerate(inputs["game"])}
        late = inputs["late"]
    folder = work/"v61/runs/confirm/blunder-candidate-6211"
    check(folder/"model.json", selection["design"]["parent"])
    policy = q.actor(check(folder/"model.safetensors", source["student_sha256"]), "rev2", guard)
    totals, seen = Counter(), set()
    rows = np.zeros((len(ids), len(PLIES), 5))
    for path, job, selected in q.shards(root/"draws", source["source"], cases):
        if job["seed"] != DRAW:
            continue
        guard()
        check(path.with_suffix(".verified"), source["receipts"][path.name])
        q.receipt(path, job)
        turns = []
        for case, played in zip(selected, read(path)["games"], strict=True):
            game = case["game"]
            if game not in ids:
                continue
            if game in seen or case["late"] != late[ids[game]]:
                raise ValueError("Wrong source game")
            seen.add(game)
            turns.extend((ids[game], *r) for r in decisions(case, played, totals))
        for i in range(0, len(turns), q.BLOCK):
            for game, k, values in evaluate(turns[i:i+q.BLOCK], policy, totals):
                rows[game, k, 0] += 1
                rows[game, k, 1:] += values
        print(len(seen), "of", len(ids), "games", flush=True)
    if (seen != set(ids) or len(ids) != source["retained"] or totals["scored"] != rows[:, :, 0].sum()
            or sum(totals[k] for k in ("forced", "finished", "scored")) != len(ids)*4*len(PLIES)):
        raise ValueError("Incomplete baseline study")
    return dict(source=SOURCE, weights=source["student_sha256"], games=len(ids), draw=DRAW,
                temperature=TEMPERATURE, seed=SEED, resamples=RESAMPLES, plies=list(PLIES),
                code=digest(Path(__file__)), environment=dict(mlx=mx.__version__, chess=chess.__version__),
                totals=totals, results=summarize(rows, late, guard))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    a = p.parse_args()
    out = a.work/"v63/question/baseline.json"
    save(out, run(a.work))
    print(out.name, digest(out))


if __name__ == "__main__":
    main()
