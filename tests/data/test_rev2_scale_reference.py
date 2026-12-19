import hashlib
import unittest

import chess
import numpy as np

from benchmarks.data.rev2_scale_reference import contact, neighborhood, summarize


class ReferenceOverlap(unittest.TestCase):
    def test_direct_match_precedes_reply_match(self):
        board = chess.Board()
        key, replies = neighborhood(board)
        self.assertEqual(len(board.move_stack), 0)
        self.assertEqual(contact(board, set(), set()), (0, False))
        self.assertEqual(contact(board, {key}, replies), (2, True))
        self.assertEqual(contact(board, set(), {key}), (2, False))
        self.assertEqual(contact(board, replies, set()), (3, False))
        self.assertEqual(contact(board, set(), replies), (3, False))
        self.assertEqual(contact(board.mirror(), {key}, set()), (2, True))

    def test_prefix_only_and_competing_overlaps(self):
        result = summarize(["a", "a", "b", "c", "d", "d"],
                           np.array([0, 0, 0, 3, 2, 2]), np.array([0, 3, 2, 2, 0, 3]))
        self.assertEqual(result["start_hits"], 2)
        self.assertEqual(result["reply_only"], 1)
        self.assertEqual(result["prefix_hits"], 4)
        self.assertEqual(result["start_clean"]["starts"], 3)
        self.assertEqual(result["start_clean"]["families"], 2)
        self.assertEqual(result["both_clean"]["starts"], 1)
        self.assertEqual(result["both_clean"]["families"], 1)
        self.assertEqual(result["both_clean"]["mask_sha256"],
                         hashlib.sha256(bytes([1, 0, 0, 0, 0, 0])).hexdigest())

    def test_require_complete_flags(self):
        for flags in ([0], [1, 2], [4, 0]):
            with self.assertRaisesRegex(ValueError, "complete scans"):
                summarize(["a", "b"], np.array(flags), np.array([0, 0]))
