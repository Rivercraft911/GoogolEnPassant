import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chess
import chess.engine

from benchmarks.reporting import rev2_repetitions as audit


def drawn(white=True, plies=1):
    return dict(opening=0, opening_plies=plies, candidate_white=white,
                line=["e2e4", "g8f6", "g1f3", "f6g8", "f3g1", "g8f6", "g1f3", "f6g8"],
                result="1/2-1/2", reason="THREEFOLD_REPETITION")


def grade(move, advantage):
    return chess.Move.from_uci(move), chess.engine.PovWdl(chess.engine.Wdl(900, 0, 100), advantage)


class RepetitionTest(unittest.TestCase):
    def test_claim_and_last_engine_choice(self):
        for white in (True, False):
            moves = [grade("f3g1", chess.BLACK), grade("e7e5" if white else "d2d4", not white)]
            with patch.object(audit, "analyze", side_effect=moves) as probe:
                row = audit.diagnose(drawn(white), None)
            self.assertEqual(row["neural_claim"], int(white))
            self.assertEqual(row["behind"], int(white))
            self.assertEqual(row["ahead"], int(not white))
            self.assertEqual(row["strong_alternative"], 1)
            self.assertEqual(row["both"], int(white))
            final, previous = (call.args[1] for call in probe.call_args_list)
            self.assertEqual(len(final.move_stack), 0)
            self.assertTrue(final.turn)
            self.assertEqual(final.halfmove_clock, 7)
            self.assertEqual(len(previous.move_stack), 7 if white else 6)
            self.assertNotEqual(previous.turn, white)

    def test_no_credit_for_same_move_or_book(self):
        with patch.object(audit, "analyze", return_value=grade("f6g8", chess.BLACK)):
            self.assertEqual(audit.diagnose(drawn(), None)["strong_alternative"], 0)
            self.assertEqual(audit.diagnose(drawn(False, 7), None)["engine_decisions"], 0)
        game = drawn()
        game["line"].pop()
        with self.assertRaises(ValueError):
            audit.diagnose(game, None)

    def test_error_if_replay_or_counts_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = dict(engine=audit.RIVALS["stockfish64"][1], levels=[1900],
                            players={"book": [dict(weights_sha256="w")]},
                            starts=[dict(line=["e2e4"], slot=0)])
            audit.save(folder/"manifest.json", manifest)
            plan = audit.digest(folder/"manifest.json")
            identity = dict(manifest=plan, starts=[0], level=1900, name="book", weights="w")
            key = "00-1900-book.json"
            audit.save(folder/key, dict(identity=identity, games=[drawn(), drawn(False)], moves=7,
                                        nodes=123, elapsed_s=1.2))
            level = dict(games=2, moves=7, nodes=123, repetitions=2)
            report = dict(manifest=plan, games=2, blocks={key: audit.digest(folder/key)},
                          levels={"book": {"1900": level}})

            def run():
                audit.save(folder/"report.json", report)
                stamp = audit.digest(folder/"report.json")
                return audit.summarize(folder, plan, stamp, None, lambda: None)

            with patch.object(audit, "jobs", return_value=[(0, [0], 1900, "book")]), \
                    patch.object(audit, "analyze", return_value=grade("f3g1", chess.WHITE)):
                self.assertEqual(run()["players"]["book"]["draws"], 2)
                (folder/"report.json").unlink()
                level["repetitions"] = 1
                with self.assertRaisesRegex(ValueError, "Counts differ"):
                    run()
                (folder/key).write_text("{}")
                with self.assertRaisesRegex(ValueError, "digest"):
                    run()


if __name__ == "__main__":
    unittest.main()
