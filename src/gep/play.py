"""Rank legal moves by policy probability. Promotions use the queen move only."""

import argparse

import chess
import numpy as np

from .board import legal_moves, predict
from .models.duel import Duel, FlatDuel
from .models.latent import DualHead
from .training.peer import PeerHead, PeerPlayer
from .training.tactics import TacticalPlayer
from .training.scale_core import ARCH
from .training.core import load_base


PLAYERS = {**ARCH, "duel": Duel, "duel-flat": FlatDuel}


def load_player(base, peer=None, dual=None, threshold=None, *, arch="reply", rounds=None):
    """Load a base checkpoint and optionally one matching head for inference."""
    if peer is not None and dual is not None:
        raise ValueError("Choose either --peer or --dual")
    if dual is None and threshold is not None:
        raise ValueError("--threshold requires --dual")
    if dual is not None and (threshold is None or not np.isfinite(threshold)):
        raise ValueError("--dual requires a finite --threshold")

    if rounds is not None and arch not in ("workspace", "compact", "echo", "echo-workspace", "echo-recall"):
        raise ValueError("Only workspace, compact, echo, echo-workspace and echo-recall support --rounds")
    if arch != "reply":
        if peer or dual:
            raise ValueError("The optional v4 heads require a v4 reply checkpoint")
        if arch not in PLAYERS:
            raise ValueError(f"Unknown architecture {arch}")
        player = PLAYERS[arch]() if rounds is None else PLAYERS[arch](rounds=rounds)
        player.load_weights(str(base), strict=True)
        player.eval()
        return player
    player = load_base(base)
    if peer is not None:
        head = PeerHead()
        head.load_weights(str(peer), strict=True)
        player = PeerPlayer(player, head)
    elif dual is not None:
        head = DualHead()
        head.load_weights(str(dual), strict=True)
        player = TacticalPlayer(player, head, threshold)
    player.eval()
    return player


def parse_position(parser, args):
    """Validate the shared one-position command line options."""
    if args.top < 1:
        parser.error("--top must be positive")
    try:
        board = chess.Board(args.fen)
    except ValueError as exc:
        parser.error(f"Invalid FEN ({exc})")
    if len(args.fen.split()) not in (4, 6) or not board.is_valid():
        parser.error("Invalid FEN or chess position")
    outcome = board.outcome()
    if outcome:
        reason = outcome.termination.name.lower().replace("_", " ")
        parser.error(f"Terminal position ({reason})")
    return board


def show_moves(player, board, top):
    """Normalize over every legal move before printing the best choices."""
    scores, flips = predict(player, [board])
    choices = legal_moves(board, flips[0])
    logits = scores[0, [index for index, _ in choices]].astype(np.float64)
    weights = np.exp(logits - logits.max())
    probabilities = weights / weights.sum()
    print("UCI    SAN        Probability")
    for i in np.argsort(-probabilities, kind="stable")[:top]:
        move = choices[i][1]
        print(f"{move.uci():6} {board.san(move):10} {probabilities[i]:.6f}")
    if any(move.promotion for _, move in choices):
        print("Promotion choices share a single slot, shown as a queen promotion.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Weights-only checkpoint")
    parser.add_argument("--arch", choices=list(PLAYERS), default="reply")
    parser.add_argument("--rounds", type=int, choices=(0, 1, 2))
    heads = parser.add_mutually_exclusive_group()
    heads.add_argument("--peer", help="Peer head checkpoint")
    heads.add_argument("--dual", help="Tactical head checkpoint")
    parser.add_argument("--threshold", type=float, help="Calibrated logit threshold for --dual")
    parser.add_argument("--fen", default=chess.STARTING_FEN, help="Quoted FEN (default starting board)")
    parser.add_argument("--top", type=int, default=5, help="Number of moves to show (default 5)")
    args = parser.parse_args(argv)
    board = parse_position(parser, args)
    try:
        player = load_player(args.base, args.peer, args.dual, args.threshold,
                             arch=args.arch, rounds=args.rounds)
        show_moves(player, board, args.top)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
