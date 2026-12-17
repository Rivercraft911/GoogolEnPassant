"""Learn one bounded preference update from paired EchoWorkspace self-play.

Use a different opening seed for testing. Reversing preference labels for
whole training openings supplies a descriptive control. The output directory
contains a private 32-weight delta and aggregate diagnostics. The production
checkpoint is never modified.
"""
import argparse
from dataclasses import dataclass
import hashlib
from itertools import product
import json
from pathlib import Path

import chess
import chess.pgn
import numpy as np

from gep.board import encode_boards, legal_moves
from .verify_half_arena import Reader, replay, require


RIVALS = ("echo-workspace", "echo", "compact-reply")
LIMIT = .0005


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def logsum(x):
    return np.logaddexp.reduce(x, axis=1)


@dataclass
class Trial:
    openings: dict
    boards: list
    ids: np.ndarray
    group: np.ndarray
    pair: np.ndarray
    scores: np.ndarray
    hidden: np.ndarray
    outcomes: np.ndarray
    hashes: dict

    def __post_init__(self):
        # A missing result is NaN. Neither censored pairs nor ties give targets.
        self.weight = self.outcomes[:, 0] - self.outcomes[:, 1]
        self.ok = np.isfinite(self.weight)
        self.weight[~self.ok] = 0.
        self.use = self.weight != 0.
        self.active = np.unique(self.group[self.use])
        i = np.arange(len(self.group))
        a, b = self.pair.T
        self.gap = self.scores[i, a] - self.scores[i, b]
        self.X = self.hidden[i, a] - self.hidden[i, b]
        self.prob = np.exp(self.scores - logsum(self.scores)[:, None])
        self.sign = np.sign(self.weight)
        self.mass = np.abs(self.weight).sum()

    def counts(self):
        by_rival = {}
        for name, w in zip(RIVALS, np.split(self.weight, len(RIVALS)), strict=True):
            by_rival[name] = dict(top1=int((w > 0).sum()), top2=int((w < 0).sum()))
        keys = [tuple(b.fen().split()[:4]) for b in self.boards]
        return dict(trajectories=int(self.outcomes.size),
                    censored_games=int((~np.isfinite(self.outcomes)).sum()),
                    complete_pairs=int(self.ok.sum()), ties=int((self.ok & ~self.use).sum()),
                    first_better=int((self.sign > 0).sum()), second_better=int((self.sign < 0).sum()),
                    informative=int(self.use.sum()), by_rival=by_rival,
                    independent_openings=len(self.openings), active_openings=len(self.active),
                    different_boards=len(set(keys)),
                    active_boards=len({k for k, u in zip(keys, self.use, strict=True) if u}))

    def grad(self, signs=None):
        """Descent direction for weighted logistic loss relative to frozen odds."""
        require(len(self.active) >= 2, "Need preferences from at least two openings")
        w = self.weight if signs is None else self.weight * signs[self.group]
        return .5 * np.einsum("b,bd->d", w, self.X) / self.mass

    def kl(self, delta):
        shift = np.einsum("bmd,d->bm", self.hidden, delta)
        loss = logsum(self.scores + shift) - logsum(self.scores)
        return float(np.mean(loss - np.sum(self.prob * shift, axis=1)))

    def update(self, signs=None):
        g = self.grad(signs)
        delta = g * min(1., .045 / max(1e-15, np.linalg.norm(g)))
        for _ in range(24):
            if self.kl(delta) <= LIMIT:
                return delta
            delta *= .5
        raise ValueError("KL backtracking failed")

    def losses(self, delta, relative=False):
        margin = np.einsum("bd,d->b", self.X, delta) + (0 if relative else self.gap)
        return np.logaddexp(0., -self.sign * margin)

    def loss(self, delta, relative=False):
        require(self.mass > 0, "No usable preferences")
        return float(np.average(self.losses(delta, relative), weights=np.abs(self.weight)))

    def measure(self, delta):
        actual = np.argmax(self.scores + np.einsum("bmd,d->bm", self.hidden, delta), axis=1)
        flip = (self.gap + np.einsum("bd,d->b", self.X, delta)) < 0
        before, after = self.loss(np.zeros(32)), self.loss(delta)
        return dict(kl=self.kl(delta), loss=after, loss_before=before,
                    loss_improvement=before - after, pair_flips=int(flip.sum()),
                    flips_informative=int((flip & self.use).sum()),
                    out_of_pair=int((actual[:, None] != self.pair).all(1).sum()),
                    full_changes=int((actual != self.pair[:, 0]).sum()),
                    pair_points_gain=float(-self.weight[flip].sum()))


def verify_root(data, i, moves, white, rank):
    board = chess.Board()
    n = 8 + int(not white)
    for move in moves[:n]:
        board.push(move)
    legal = legal_moves(board, not white)
    count = len(legal)
    require(board.turn == white and 2 <= count == int(data["legal_count"][i]) <= 80,
            "Unexpected first student decision")
    ids = data["move_ids"][i]
    np.testing.assert_array_equal([k for k, _ in legal], ids[:count])
    scores = data["scores"][i].astype(float)
    scores[count:] = -np.inf
    require(np.isfinite(scores[:count]).all(), "Non-finite move score")
    pair = data["indices"][i].astype(int)
    np.testing.assert_array_equal(np.argsort(-scores, kind="stable")[:2], pair)
    prob = np.exp(scores - np.logaddexp.reduce(scores))
    np.testing.assert_allclose(prob, data["probabilities"][i], atol=1e-6)
    require(data["action"][i] == pair[rank] and legal[pair[rank]][1] == moves[n],
            "The student did not play the assigned candidate")
    h = data["hidden"][i].astype(float)
    require(np.isfinite(h).all() and h.shape == (80, 32), "Invalid final-layer features")
    return board, ids, pair, scores, h


def load(folder, seed, checkpoint, pairs):
    root = folder / str(seed)
    meta = json.loads((root / "stats.json").read_text())
    require(meta["seed"] == seed and meta["weights"]["echo-workspace"] == checkpoint,
            "Wrong sampling seed or student")
    openings, rows, hashes = {}, [], {}
    for rival in RIVALS:
        pgn, archive = root / (rival + ".pgn"), root / (rival + ".npz")
        for path, key in ((pgn, "pgn"), (archive, "archive")):
            hashes[path.name] = digest(path)
            require(hashes[path.name] == meta[rival][key], "Self-play source digest mismatch")
        with np.load(archive, allow_pickle=False) as src:
            data = dict(src)
        index = {(int(r), bool(w)): i for i, (r, w) in
                 enumerate(zip(data["round"], data["white"], strict=True))}
        require(len(index) == len(data["round"]) == pairs * 4, "Missing or duplicate games")
        verified = {}
        with pgn.open() as stream:
            for j in range(4 * pairs):
                game = chess.pgn.read_game(stream, Visitor=Reader)
                require(game and not game.errors and game.board().fen() == chess.STARTING_FEN,
                        "Missing or invalid game")
                white = game.headers["White"] == "student"
                require(game.headers["Black" if white else "White"] == rival
                        and game.headers["White" if white else "Black"] == "student",
                        "Wrong opponent or student")
                r = int(game.headers["Round"])
                g, rank = divmod(r - 1, 2)
                require(0 <= g < pairs and (r, white) not in verified, "Unexpected game number")
                moves = list(game.mainline_moves())
                prefix = [m.uci() for m in moves[:8]]
                require(openings.setdefault(g, prefix) == prefix, "Mismatched opening")
                _, _, _, result = replay(game, prefix, 240, white, str(j))
                root_data = verify_root(data, index[r, white], moves, white, rank)
                verified[r, white] = (*root_data, result)
            require(chess.pgn.read_game(stream) is None, "Extra game")
        for g in range(pairs):
            for white in (False, True):
                first, second = verified[2*g+1, white], verified[2*g+2, white]
                require(first[0].move_stack == second[0].move_stack, "Mismatched decision histories")
                for a, b in zip(first[1:-1], second[1:-1], strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-5)
                rows.append((first[0], first[1], g, *first[2:-1], [first[-1], second[-1]]))
    fields = list(zip(*rows, strict=True))
    return Trial(openings, list(fields[0]), *[np.asarray(t) for t in fields[1:-1]],
                 np.array(fields[-1], float), hashes)


def check_model(trial, delta, base):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    mx.disable_compile()
    from gep.play import load_player
    from gep.models.backbone import count_params

    player = load_player(base, arch="echo-workspace")
    require(count_params(player) == 470494 < 942057/2, "Unexpected student size")
    x, aux, _ = encode_boards(trial.boards)
    valid = np.isfinite(trial.scores)
    moves = np.stack(divmod(trial.ids.astype(np.int32), 64), axis=2)
    batch = [mx.array(v) for v in [x, aux, moves, valid]]
    before = np.asarray(player(*batch)[0])
    np.testing.assert_allclose(before[valid], trial.scores[valid], atol=2e-5)
    player.delta.weight += mx.array(delta[None], dtype=mx.float32)
    after = np.asarray(player(*batch)[0])
    expected = trial.scores + np.einsum("bmd,d->bm", trial.hidden, delta)
    err = float(np.max(abs(after[valid] - expected[valid])))
    require(err < 2e-5, "Cached scorer differs from direct execution")
    return err


def evaluate(train, test, delta):
    """Enumerate every opening-level sign pattern and check holdout sensitivity."""
    require(len(test.active) >= 2, "Too few informative held-out openings")
    g, h = train.grad(), test.grad()
    denom = np.linalg.norm(g) * np.linalg.norm(h)
    cosine = float((g @ h) / denom) if denom else None
    before = test.loss(np.zeros(32))
    changes = []
    for signs in product([-1., 1.], repeat=len(train.openings)):
        candidate = train.update(np.array(signs))
        changes.append(before - test.loss(candidate))
    require(np.isclose(changes[-1], before - test.loss(delta)), "Control identity mismatch")
    controls = dict(count=len(changes), mean_loss_improvement=float(np.mean(changes)),
                    sd=float(np.std(changes)),
                    at_least_observed=int(np.sum(np.array(changes) >= changes[-1] - 1e-12)),
                    interval_05_95=np.quantile(changes, [.05, .95]).tolist())
    gain = test.losses(np.zeros(32)) - test.losses(delta)
    drop = [float(np.average(gain, weights=np.abs(test.weight) * (test.group != i)))
            for i in test.openings]
    return dict(gradient_cosine=cosine, opening_sign_controls=controls,
                omit_one_holdout_opening_range=[min(drop), max(drop)])


def run(args):
    checkpoint = digest(args.base)
    train = load(args.data, args.train_seed, checkpoint, args.pairs)
    delta = train.update()
    eps = 1e-5
    err = abs((train.loss(-delta*eps, True) - train.loss(delta*eps, True)) / (2*eps)
              - train.grad() @ delta)
    require(err < 1e-8, "Gradient check failed")
    step = dict(norm=float(np.linalg.norm(delta)), gradient_error=float(err),
                train=train.measure(delta), train_max_logit_error=check_model(train, delta, args.base))
    test = load(args.data, args.test_seed, checkpoint, args.pairs)
    for n in (2, 8):
        groups = [{tuple(seq[:n]) for seq in t.openings.values()} for t in (train, test)]
        require(len(groups[0] | groups[1]) == 2 * args.pairs, "Opening histories overlap")
    keys = [{tuple(b.fen().split()[:4]) for b in t.boards} for t in (train, test)]
    require(not keys[0].intersection(keys[1]), "Decision positions overlap")
    controls = evaluate(train, test, delta)
    step.update(holdout=test.measure(delta), holdout_max_logit_error=check_model(test, delta, args.base))
    require(checkpoint == digest(args.base), "Student checkpoint changed during verification")
    args.out.mkdir(parents=True, exist_ok=False)
    delta_file = args.out / "delta.npy"
    np.save(delta_file, delta)
    summary = dict(checkpoint=checkpoint, parameters=470494, train_seed=args.train_seed,
                   test_seed=args.test_seed, train=train.counts(), train_sources=train.hashes,
                   holdout=test.counts(), holdout_sources=test.hashes, step=step, **controls,
                   delta=digest(delta_file))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(step["holdout"], indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "base", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--train-seed", type=int, default=12501)
    parser.add_argument("--test-seed", type=int, default=12502)
    parser.add_argument("--pairs", type=int, default=8, help="Opening count per split")
    args = parser.parse_args(argv)
    if args.train_seed == args.test_seed or not 2 <= args.pairs <= 12:
        parser.error("Choose distinct seeds and 2–12 openings per split")
    if args.out.exists():
        parser.error("Choose a fresh output directory")
    run(args)


if __name__ == "__main__":
    main()
