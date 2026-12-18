"""Legal policy from the vanilla BT4-it332 ONNX export, without search.

Encoding reference: Leela Chess Zero v0.32.1, src/neural/encoder.cc. The
archive adapter uses only information in GEP's mover-normalized tensors.
The history adapter is for the independent teacher comparison.
"""

import hashlib

import chess
import numpy as np

from gep.board import encode_boards, encode_fen


NETWORK = "e6ada9d6c4a769bfab3aa0848d82caeb809aa45f83e6c605fc58a31d21bdd618"
EXPORTS = {
    "4206710c9adf00137f6592f7d5de8991ba1603be72716612caa43977a930bcb0": "f32",
    "162dfada7efc70c39ccff424567e86e022a7d40ad114fb1e5eb87db009e8a3ba": "f16",
}
ENCODING = "classic112-fen-only-normalized-white-zero-clock-v1"
ORDER = "c4c47aca96e213995c772d1aab24498e3ad9c91209d3467889f20fa1a10678dd"
START = encode_fen(chess.STARTING_FEN)[0]


def policy_map():
    """The first 1792 entries also encode knight promotions. GEP plays queens."""
    table = np.full((2, 64, 64), -1, np.int32)
    names = []
    for a in chess.SQUARES:
        for b in chess.SQUARES:
            dx, dy = abs(a % 8 - b % 8), abs(a // 8 - b // 8)
            if a != b and (dx == dy or not dx * dy or dx * dy == 2):
                table[0, a, b] = len(names)
                names.append(chess.square_name(a) + chess.square_name(b))
    for a in range(48, 56):
        for b in range(56, 64):
            if abs(a % 8 - b % 8) <= 1:
                table[1, a, b] = len(names)
                names.extend(chess.square_name(a) + chess.square_name(b) + p for p in "qrb")
    if hashlib.sha256(" ".join(names).encode()).hexdigest() != ORDER:
        raise ValueError("Changed Leela policy order")
    return table


POLICY = policy_map()


def indices(x, moves, legal):
    """Handle king-to-rook castling and queen promotions in the mover's frame."""
    if (x.shape != (len(moves), 64) or moves.shape != (*legal.shape, 2) or legal.ndim != 2
            or legal.dtype != np.bool_ or moves.dtype.kind not in "iu" or not legal.any(1).all()
            or (moves[legal] < 0).any() or (moves[legal] > 63).any()):
        raise ValueError("Invalid legal support")
    src, dst = np.where(legal[..., None], moves, 0).transpose(2, 0, 1)
    piece = np.take_along_axis(x, src, axis=1)
    king = (piece == 6) & (src == 4)
    dst = np.where(king & (dst == 6), 7, np.where(king & (dst == 2), 0, dst))
    queen = (piece == 1) & (dst >= 56)
    result = POLICY[queen.astype(np.int32), src, dst]
    ordered = np.sort(np.where(legal, result, -1), axis=1)
    if ((result[legal] < 0).any() or ((piece[legal] < 1) | (piece[legal] > 6)).any()
            or ((ordered[:, 1:] >= 0) & (np.diff(ordered, axis=1) == 0)).any()):
        raise ValueError("Missing or duplicate Leela policy index")
    return np.where(legal, result, 0)


def archive_planes(x, aux):
    """Reconstruct normalized standard chess as a standalone FEN, history fill fen_only."""
    n = len(x)
    if (x.shape != (n, 64) or aux.shape != (n, 2) or not n or x.dtype.kind not in "iu"
            or aux.dtype.kind not in "iu" or (x < 0).any() or (x > 12).any()
            or (aux < 0).any() or (aux[:, 0] > 15).any() or (aux[:, 1] > 8).any()):
        raise ValueError("Invalid normalized positions")
    planes = np.zeros((n, 112, 64), np.float32)
    history = planes[:, :104].reshape(n, 8, 13, 64)
    history[:, :, :12] = x[:, None, None, :] == np.arange(1, 13)[None, None, :, None]
    history[(x == START).all(1) & (aux[:, 0] == 15), 1:] = 0.
    rows = np.flatnonzero(aux[:, 1])
    f = aux[rows, 1].astype(np.int32) - 1
    if (x[rows, f + 32] != 7).any() or (x[rows, f + 48] != 0).any() or (x[rows, f + 40] != 0).any():
        raise ValueError("Invalid double pawn push")
    history[rows, 1:, 6, f + 32] = 0.
    history[rows, 1:, 6, f + 48] = 1.
    rights = aux[:, :1] & np.array([2, 1, 8, 4])
    planes[:, 104:108] = (rights != 0)[..., None]
    planes[:, 111] = 1.
    return planes.reshape(n, 112, 8, 8)


def history_planes(boards):
    """Use the original turn, clock, repetitions and up to seven real ancestors."""
    x, aux, flips = encode_boards(boards)
    planes = archive_planes(x, aux).reshape(-1, 112, 64)
    for i, board in enumerate(boards):
        if board.chess960 or board.root().fen() != chess.STARTING_FEN:
            raise ValueError("Full history requires a standard game from the initial position")
        planes[i, :104] = 0.
        planes[i, 108] = flips[i]
        planes[i, 109] = board.halfmove_clock
        older = board.copy()
        for j in range(8):
            for sq, piece in older.piece_map().items():
                channel = piece.piece_type - 1 + 6 * (piece.color != board.turn)
                planes[i, 13 * j + channel, sq ^ (56 if flips[i] else 0)] = 1.
            if older.is_repetition(2):
                planes[i, 13 * j + 12] = 1.
            if not older.move_stack:
                break
            older.pop()
    return planes.reshape(-1, 112, 8, 8)


def legal_policy(logits, slots, legal):
    if (logits.shape != (len(legal), 1858) or not np.isfinite(logits).all()
            or slots.shape != legal.shape or not legal.any(1).all()):
        raise ValueError("Invalid Leela predictions")
    z = np.take_along_axis(logits.astype(np.float32), slots, axis=1)
    z = np.where(legal, z, -np.inf)
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


class Teacher:
    """Use only pinned lc0 leela2onnx exports with the vanilla policy head."""

    def __init__(self, path, device="cpu"):
        import onnxruntime as ort

        with path.open("rb") as stream:
            self.sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if self.sha not in EXPORTS or device not in ("cpu", "cuda"):
            raise ValueError("Unknown teacher export or backend")
        provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"Missing {provider}")
        if device == "cuda":
            ort.preload_dlls(directory="")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.net = ort.InferenceSession(str(path), options, providers=[provider])
        self.net.disable_fallback()
        self.dtype = np.float16 if EXPORTS[self.sha] == "f16" else np.float32
        inp, = self.net.get_inputs()
        outputs = {o.name: o.shape[1:] for o in self.net.get_outputs()}
        if (self.net.get_providers()[0] != provider or inp.name != "/input/planes"
                or inp.shape[1:] != [112, 8, 8] or outputs.get("/output/policy") != [1858]):
            raise ValueError("Wrong teacher graph or provider")

    def __call__(self, x, aux, moves, legal, *, boards=None):
        slots = indices(x, moves, legal)
        if boards is not None:
            expected, flags, _ = encode_boards(boards)
            if not np.array_equal(x, expected) or not np.array_equal(aux, flags):
                raise ValueError("History does not describe these positions")
            planes = history_planes(boards)
        else:
            planes = archive_planes(x, aux)
        raw, = self.net.run(["/output/policy"], {"/input/planes": planes.astype(self.dtype, copy=False)})
        return legal_policy(raw, slots, legal)
