"""One CPU-only policy-gradient step against a frozen peer. No weights are saved."""
import argparse
from collections import Counter
import json
from pathlib import Path

import chess
import mlx.core as mx
import numpy as np

from gep.board import legal_moves, predict


def openings(n, seed):
    """Use only uniform legal moves. Keep each opening's first pair of moves unique."""
    if not 1 <= n <= 256:
        raise ValueError("Expected 1 to 256 openings")
    rng = np.random.default_rng(seed)
    starts, prefixes, seen = [], set(), set()
    while len(starts) < n:
        board = chess.Board()
        for _ in range(8):
            options = list(board.legal_moves)
            board.push(options[rng.integers(len(options))])
            if board.outcome(claim_draw=True):
                break
        else:
            prefix = tuple(board.move_stack[:2])
            key = tuple(board.fen().split()[:4])
            if prefix not in prefixes and key not in seen:
                starts.append(board)
                prefixes.add(prefix)
                seen.add(key)
    return starts


class LogReadout:
    """Record the exact 32 numbers entering the last linear move scorer."""

    def __init__(self, anchor):
        self.anchor = anchor

    def __getattr__(self, key):
        return getattr(self.anchor, key)

    def delta(self, hidden):
        self.hidden = np.asarray(hidden)
        return self.anchor.delta(hidden)

    def __call__(self, pieces, aux, moves, legal):
        from gep.models.echo import EchoModel
        from gep.models.latent import policy_from_features

        # Echo exchanges endpoint evidence before its final read. Intercept
        # delta in the actual Echo forward instead of emulating that read.
        if type(self.anchor) is EchoModel:
            return EchoModel.__call__(self, pieces, aux, moves, legal)

        x = self.anchor.features(pieces, aux)
        return policy_from_features(self, x, moves, legal)


def softmax(scores):
    z = np.asarray(scores, dtype=np.float64)
    w = np.exp(z - z.max())
    return w / w.sum()


def reward(outcome, white):
    """A truncation supplies no target. A draw supplies zero return."""
    if outcome is None:
        return None
    if outcome.winner is None:
        return 0
    return 1 if outcome.winner == white else -1


def rollouts(anchor, peer, starts, seed, sample_plies=20, cap=240, *, records=None):
    """Sample early moves then play greedily. Optionally retain games for PGN export."""
    reader = LogReadout(anchor)
    live = {(i, white): b.copy() for i, b in enumerate(starts) for white in (True, False)}
    moves = {k: [] for k in live}
    generators = {k: np.random.default_rng([seed, k[0], int(k[1])]) for k in live}
    games = {}
    for ply in range(cap):
        groups = [[], []]
        for key, board in live.items():
            groups[int(board.turn != key[1])].append(key)
        for side, keys in enumerate(groups):
            if not keys:
                continue
            player = peer if side else (reader if ply < sample_plies else anchor)
            logits, flips = predict(player, [live[k] for k in keys])
            for row, key in enumerate(keys):
                board = live[key]
                ids, options = zip(*legal_moves(board, flips[row]))
                scores = logits[row, list(ids)]
                if ply < sample_plies:
                    probabilities = softmax(scores)
                    action = int(generators[key].choice(len(options), p=probabilities))
                    if side == 0:
                        hidden = reader.hidden[row, :len(options)].astype(np.float64)
                        moves[key].append((probabilities, hidden, action))
                else:
                    action = int(scores.argmax())
                board.push(options[action])
                end = board.outcome(claim_draw=True)
                if end or ply + 1 == cap:
                    games[key] = (reward(end, key[1]), moves[key])
                    if records is not None:
                        result = end.result() if end else "*"
                        reason = end.termination.name if end else "PLY_LIMIT"
                        records[key] = (board, result, reason)
                    del live[key]
        if not live:
            break
    return games


def gradient(games):
    """REINFORCE with game-level return and the exact linear-softmax derivative."""
    finished = [game for game in games.values() if game[0] is not None]
    if not finished:
        raise ValueError("No completed games")
    grad = np.zeros(32)
    rows = []
    for result, turns in finished:
        for p, h, action in turns:
            grad += result * (h[action] - (p[:, None] * h).sum(axis=0))
            rows.append((p, h))
    if not rows:
        raise ValueError("No sampled turns")
    return grad / len(finished), rows


def bounded_step(grad, rows, max_norm=.1, kl_limit=.001):
    """Backtrack using training positions only. KL is measured in nats per turn."""
    norm = np.linalg.norm(grad)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("No finite nonzero policy gradient")
    step = grad * min(1., max_norm / norm)
    for _ in range(30):
        changes = [(features * step).sum(axis=1) for _, features in rows]
        # KL(p || softmax(log p + change)) = log E_p[exp(change)] - E_p[change].
        kl = np.mean([np.log((p * np.exp(c - c.max())).sum()) + c.max() - (p * c).sum()
                      for (p, _), c in zip(rows, changes, strict=True)])
        if 0 <= kl <= kl_limit:
            return step, float(kl)
        step *= .5
    raise ValueError("Could not bound KL")


def paired_change(before, after, seed):
    """Keep the original opening and both colors together when resampling."""
    if any(game[1] == "*" for run in (before, after) for game in run.values()):
        return None
    pairs = len(before) // 2

    def points(run, key):
        result = run[key][1]
        if result == "1/2-1/2":
            return .5
        return float((result == "1-0") == key[1])

    delta = np.array([sum(points(after, (i, side)) - points(before, (i, side))
                          for side in (True, False)) / 2 for i in range(pairs)])
    boot = np.random.default_rng(seed).choice(delta, (20000, pairs)).mean(axis=1)
    return dict(delta_pp=100 * float(delta.mean()),
                paired_interval_pp=(100 * np.quantile(boot, [.025, .975])).tolist(),
                improved=int((delta > 0).sum()), unchanged=int((delta == 0).sum()),
                worsened=int((delta < 0).sum()))


def main(argv=None):
    mx.set_default_device(mx.cpu)
    from .half_arena import play, summarize
    from gep.play import load_player
    from gep.training.core import digest

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("anchor", "peer", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=55091)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Choose a fresh report path")
    starts = openings(80, args.seed)
    train, test = starts[:48], starts[48:]
    hashes = {name: digest(path) for name, path in (("compact-reply", args.anchor), ("echo", args.peer))}
    anchor = load_player(args.anchor, arch="compact-reply")
    peer = load_player(args.peer, arch="echo")
    games = rollouts(anchor, peer, train, args.seed + 1)
    grad, rows = gradient(games)
    step, kl = bounded_step(grad, rows)
    counts = Counter(outcome for outcome, _ in games.values())
    update = dict(wins=counts[1], draws=counts[0], losses=counts[-1], capped=counts[None],
                  sampled_turns=len(rows), norm=float(np.linalg.norm(step)), mean_train_kl=kl,
                  delta=step.tolist())
    print("Training", {k: v for k, v in update.items() if k != "delta"}, flush=True)

    candidate = load_player(args.anchor, arch="compact-reply")
    candidate.delta.weight = candidate.delta.weight + mx.array(step[None], dtype=mx.float32)
    before = play([anchor, peer], test, 240)
    after = play([candidate, peer], test, 240)
    changed = sum(before[k][0].move_stack != after[k][0].move_stack for k in before)
    record = dict(seed=args.seed, sha256=hashes, train=update, holdout_before=summarize(before),
                  holdout_after=summarize(after), changed_games=changed,
                  paired_change=paired_change(before, after, args.seed + 2),
                  changed_results=sum(before[k][1] != after[k][1] for k in before), promoted=False)
    for key in ("holdout_before", "holdout_after"):
        record[key]["uncertainty"] = (
            "Resamples complete opening pairs. Fresh random starts can overlap pretraining. "
            "This excludes variation across training seeds.")
    print("Before", record["holdout_before"]["score"], "after", record["holdout_after"]["score"],
          "changed games", changed, "changed results", record["changed_results"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        print(json.dumps(record, allow_nan=False, indent=2), file=stream)


if __name__ == "__main__":
    main()
