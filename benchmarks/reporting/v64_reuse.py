"""Count repeated player inputs in the recorded development matches before trying memoization."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import chess

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_league import RIVALS
from benchmarks.evaluation.rev2_matches import read, save
from benchmarks.reporting import rev2_endpoint_games as games, v64_endpoints
from benchmarks.evaluation.v64_endpoints import guard


def position(b):
    """The original encoders use standard FEN including a legal EP square, excluding clocks."""
    return (b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings, b.occupied_co[chess.WHITE],
            b.turn, b.clean_castling_rights(), b.ep_square if b.has_legal_en_passant() else None)


class Counts:
    def __init__(self):
        self.moves = defaultdict(dict)
        self.seen = Counter()
        self.conflicts = Counter()
        self.games = 0

    def add(self, pair, row):
        b = chess.Board()
        self.games += 1
        for ply, uci in enumerate(row["line"]):
            if ply >= row["opening_plies"]:
                who = pair[int(b.turn != row["candidate_white"])]
                self.seen[who] += 1
                first = self.moves[who].setdefault(position(b), uci)
                self.conflicts[who] += first != uci
            b.push_uci(uci)

    def report(self, group):
        cases = sum(self.seen[k] for k in group)
        unique = sum(len(self.moves[k]) for k in group)
        if not cases:
            raise ValueError("No recorded decisions")
        return dict(players=len(group), decisions=cases, unique=unique, repeats=cases-unique,
                    different_moves=sum(self.conflicts[k] for k in group), repeat_fraction=1-unique/cases)


def run(work):
    guard(work)
    sources = v64_endpoints.baseline()["sources"]
    src = read(check(games.RESULTS/"v63-endpoint-games.json", sources["games"]))
    plan = read(check(games.RESULTS/"v63-size-plan.json", src["sources"]["size-plan"]))
    root = work/"v63/size/endpoint-games"
    counts = Counts()
    for name, schedules in src["scores"].items():
        model, rival = name.split("-vs-")
        for mark, group in schedules.items():
            for item in group["by_seed"]:
                guard(work)
                folder = games.location(work, root, model, int(mark), item["seed"], rival, plan["contract"])
                summary = read(check(folder/"summary.json", item["receipt"]))
                pair = (summary["candidate"]["weights_sha256"], summary["opponent"]["weights_sha256"])
                if pair != (item["weights"], RIVALS[rival][1]) or summary["openings_sha256"] != src["openings"]:
                    raise ValueError("Changed opponent, student or openings")
                before = counts.games
                for file, stamp in sorted(summary["blocks_sha256"].items()):
                    block = read(check(folder/file, stamp))
                    for row in block["games"]:
                        counts.add(pair, row)
                if counts.games-before != 2*src["starts"]:
                    raise ValueError("Incomplete history")
    fixed = {r: RIVALS[r][1] for r in ("l1", "pawn")}
    return dict(role="development", games=counts.games, source=sources["games"], chess=chess.__version__,
                all=counts.report(list(counts.seen)), students=counts.report(set(counts.seen)-set(fixed.values())),
                **{r: counts.report([k]) for r, k in fixed.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    args = p.parse_args()
    work = args.work.resolve()
    data = run(work)
    save(work/"v64/speed/reuse.json", data)
    print(data)


if __name__ == "__main__":
    main()
