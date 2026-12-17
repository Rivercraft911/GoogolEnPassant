"""Take three outcome-only steps from Echo against three frozen opponents.

Run on CPU, one seed per new directory. Supply the original 208-entry
openings.json and seed to reproduce a trial, or omit --openings for fresh
random legal starts. Pass --prior-trial OTHER/openings.json to keep a second
trial separate. No opening check rules out overlap with pretraining.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from gep.board import encode_fen, legal_moves, predict

# The arena imports models with static MLX geometry. Build those arrays on
# CPU when launched directly, without changing devices when imported.
if __name__ == "__main__":
    mx.set_default_device(mx.cpu)

from .half_arena import play, read_openings, summarize, write_pgn
from .outcome_pilot import (LogReadout, bounded_step, gradient, openings,
                           paired_change, rollouts, softmax)


RIVALS = ("echo", "compact-reply", "workspace")
ROUNDS, PER_RIVAL, TEST = 3, 16, 64
TRAIN = ROUNDS * len(RIVALS) * PER_RIVAL
CAP = 240


def family(board):
    x, rights, _, _ = encode_fen(board.fen())
    pieces = x.tobytes()
    if not rights:
        pieces = min(pieces, x.reshape(8, 8)[:, ::-1].tobytes())
    return rights, pieces


def book(path):
    records = json.loads(path.read_text())
    if not isinstance(records, list) or len(records) != TRAIN + TEST:
        raise ValueError(f"Expected exactly {TRAIN + TEST} opening histories")
    return read_openings(path, TRAIN + TEST)


def starts(seed, supplied=None, prior=()):
    """Require disjoint endpoints, three-ply histories and train/test first pairs."""
    families, histories, train, test = set(), set(), set(), set()

    def accept(board, held):
        if len(board.move_stack) != 8:
            raise ValueError("Each opening must have eight plies")
        key = family(board)
        prefix = tuple(board.move_stack[:3])
        pair = prefix[:2]
        if key in families or prefix in histories or pair in test or (held and pair in train):
            return False
        families.add(key)
        histories.add(prefix)
        (test if held else train).add(pair)
        return True

    def validate(group):
        for i, board in enumerate(group):
            if not accept(board, i >= TRAIN):
                raise ValueError("Overlapping opening families or prefixes")
        return group

    for previous in prior:
        validate(book(previous))
    if supplied:
        return validate(book(supplied))

    # Reserve tests first. Different training starts may share a two-ply prefix.
    groups = []
    for held, size in ((True, TEST), (False, TRAIN)):
        group = []
        for attempt in range(8):
            pool = openings(210, seed + 1000 * attempt + (50000 if held else 0))
            for board in pool:
                if accept(board, held):
                    group.append(board)
                    if len(group) == size:
                        break
            if len(group) == size:
                break
        else:
            raise ValueError("Not enough distinct starts after exclusions")
        groups.append(group)
    return groups[1] + groups[0]


def directional_error(games, grad):
    """Check a directional derivative of the sampled log policy objective."""
    direction = np.linspace(-.15, .14, 32)

    def objective(eps):
        total = 0.
        count = 0
        for outcome, turns in games.values():
            if outcome is None:
                continue
            count += 1
            for p, hidden, action in turns:
                logits = np.log(np.clip(p, 1e-300, None)) + (hidden * direction).sum(1) * eps
                total += outcome * np.log(softmax(logits)[action])
        return total / count

    numerical = (objective(1e-5) - objective(-1e-5)) / 2e-5
    error = float(abs(numerical - (direction * grad).sum()))
    if not error < 1e-6:
        raise ValueError("Incorrect policy gradient")
    return error


def update(student, peers, boards, seed, index, out, initial):
    """Collect all three opponents' outcomes before changing the student."""
    probe = LogReadout(student)
    original, flips = predict(student, boards[:12])
    recorded, probe_flips = predict(probe, boards[:12])
    np.testing.assert_array_equal(original, recorded)
    np.testing.assert_array_equal(flips, probe_flips)
    games, parts = {}, {}
    for j, name in enumerate(RIVALS):
        rollout_seed = seed + 100 * (len(RIVALS) * index + j + 1)
        subset = boards[j * PER_RIVAL:(j + 1) * PER_RIVAL]
        records = {}
        result = rollouts(student, peers[name], subset, rollout_seed, cap=CAP, records=records)
        if len(result) != 2 * PER_RIVAL or result.keys() != records.keys():
            raise ValueError("Incomplete opponent match")
        write_pgn(out / f"train-{index}-{name}.pgn", records, ("student", name))
        games.update({(j, *key): game for key, game in result.items()})
        c = Counter(outcome for outcome, _ in result.values())
        parts[name] = dict(seed=rollout_seed, wins=c[1], draws=c[0], losses=c[-1], capped=c[None])
    grad, rows = gradient(games)
    error = directional_error(games, grad)
    step, kl = bounded_step(grad, rows, max_norm=.045, kl_limit=.0005)
    previous = np.asarray(student.delta.weight).copy()
    student.delta.weight = student.delta.weight + mx.array(step[None], dtype=mx.float32)
    np.testing.assert_array_equal(initial, np.asarray(peers["echo"].delta.weight))
    shifted, _ = predict(student, boards[:12])
    for row, board in enumerate(boards[:12]):
        ids = [k for k, _ in legal_moves(board, flips[row])]
        expected = (probe.hidden[row, :len(ids)] * step).sum(axis=1)
        np.testing.assert_allclose(shifted[row, ids] - original[row, ids], expected, atol=1e-5)
    current = np.asarray(student.delta.weight)
    np.save(out / f"step-{index}.npy", (current - previous)[0])
    return dict(round=index, opponents=parts, sampled_turns=len(rows),
                step_norm=float(np.linalg.norm(step)), mean_train_kl=kl,
                cumulative_norm=float(np.linalg.norm(current - initial)), finite_diff_error=error)


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        print(json.dumps(value, indent=2, allow_nan=False), file=stream)


def run(paths, boards, seed, out):
    from gep.play import load_player
    from gep.training.core import digest

    hashes = {name: digest(path) for name, path in paths.items()}
    peers = {name: load_player(paths[name], arch=name) for name in RIVALS}
    anchor = peers["echo"]
    student = load_player(paths["echo"], arch="echo")
    initial = np.asarray(anchor.delta.weight).copy()
    out.mkdir(parents=True, exist_ok=False)
    save(out / "openings.json", [dict(uci=[m.uci() for m in b.move_stack], fen=b.fen(), index=i)
                                 for i, b in enumerate(boards)])
    steps = []
    for i in range(ROUNDS):
        size = PER_RIVAL * len(RIVALS)
        step = update(student, peers, boards[i * size:(i + 1) * size], seed, i, out, initial)
        steps.append(step)
        print("Round", i + 1, step, flush=True)
    save(out / "training.json", steps)
    np.save(out / "delta.npy", (np.asarray(student.delta.weight) - initial)[0])

    pawn = load_player(paths["pawn"], arch="pawn")
    holdout = boards[TRAIN:]
    before = play([anchor, pawn], holdout, CAP)
    after = play([student, pawn], holdout, CAP)
    for stage, games in (("before", before), ("after", after)):
        write_pgn(out / f"{stage}.pgn", games, ("echo", "pawn"))
    if hashes != {k: digest(path) for k, path in paths.items()}:
        raise ValueError("Input weights changed")
    report = dict(opening_seed=seed, bootstrap_seed=seed + 20, sha256=hashes, student="echo",
                  training_rivals=RIVALS, test_rival="pawn", n_train_pairs=TRAIN,
                  n_holdout_pairs=TEST, train=steps, holdout_before=summarize(before),
                  holdout_after=summarize(after), paired_change=paired_change(before, after, seed + 20),
                  changed_games=sum(before[k][0].move_stack != after[k][0].move_stack for k in before),
                  changed_results=sum(before[k][1] != after[k][1] for k in before), promoted=False,
                  delta_hash=digest(out / "delta.npy"), openings_hash=digest(out / "openings.json"),
                  pgn_hashes={p.name: digest(p) for p in sorted(out.glob("*.pgn"))})
    save(out / "summary.json", report)
    return report


def main(argv=None):
    mx.set_default_device(mx.cpu)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in RIVALS + ("pawn",):
        parser.add_argument("--" + name, dest=name, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, help="Opening and rollout seed")
    parser.add_argument("--openings", type=Path, help="Replay a saved trial book")
    parser.add_argument("--prior-trial", type=Path, action="append", default=[],
                        help="Exclude a previous trial's opening book. Repeat as needed.")
    parser.add_argument("--out", type=Path, required=True, help="New directory for PGNs and reports")
    args = parser.parse_args(argv)
    if args.seed < 0 or args.out.exists():
        parser.error("Use a nonnegative seed and a fresh output directory")
    paths = {k: vars(args)[k] for k in RIVALS + ("pawn",)}
    boards = starts(args.seed, args.openings, args.prior_trial)
    result = run(paths, boards, args.seed, args.out)
    print("Paired change", result["paired_change"])


if __name__ == "__main__":
    main()
