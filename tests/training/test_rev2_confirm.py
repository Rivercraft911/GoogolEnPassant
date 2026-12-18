import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.training.rev2_confirm import checkpoint, digest, order, suites, trainer_lock, transfer


class ConfirmationScheduleTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_interleaves_matched_pairs(self):
        spec = dict(seeds=dict(blunder=[1, 2, 3], book=[4, 5, 6]),
                    candidate=dict(variant="memory", blend=.8, method="raw"))
        rows = list(order(spec, ["blunder", "book"]))
        self.assertEqual([s for _, s, _ in rows], [1, 4, 2, 5, 3, 6])
        for i, (size, _, arms) in enumerate(rows):
            self.assertEqual(size, ("blunder", "book")[i % 2])
            self.assertEqual(list(arms)[0], "candidate" if 2 <= i < 4 else "archive")
            self.assertEqual(arms["archive"], dict(variant="echo", blend=0., method="raw"))
            self.assertEqual(arms["candidate"], spec["candidate"])

    def test_wait_for_final_checkpoint_and_check_digest(self):
        path = self.root / "model.safetensors"
        path.write_bytes(b"model")
        marker = path.with_suffix(".json")
        record = dict(weights_sha256=digest(path))
        with self.assertRaises(FileNotFoundError):
            checkpoint(path, False, lambda: None)
        with patch("time.sleep", side_effect=lambda _: marker.write_text(json.dumps(record))):
            self.assertEqual(checkpoint(path, True, lambda: None), record)
        path.write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            checkpoint(path, True, lambda: None)

    def test_exclusive_training(self):
        with trainer_lock(self.root):
            with self.assertRaises(BlockingIOError), trainer_lock(self.root):
                self.fail("Second trainer acquired the lock")
        with trainer_lock(self.root):
            self.assertTrue((self.root / "v27/control/gpu.lock").exists())

    def test_stockfish_transfer_uses_both_arms_and_separate_budgets(self):
        book = self.root / "openings/transfer.json"
        book.parent.mkdir()
        book.write_text("[]")
        engine = self.root / "stockfish"
        engine.write_bytes(b"engine")
        spec = dict(openings=dict(transfer=digest(book)), seeds=dict(book=[1, 2, 3]),
                    releases=dict(book="book"))
        score = dict(score=.2, paired_bootstrap_95pct=[.1, .3])
        with patch("benchmarks.data.rev2_suites.STOCKFISH", digest(engine)), \
                patch("benchmarks.training.rev2_confirm.stockfish", return_value=score) as run, \
                patch("benchmarks.training.rev2_confirm.aggregate", return_value=score) as pool, \
                patch("builtins.print"):
            for arm in ("archive", "candidate"):
                transfer(self.root, self.root, spec, "book", 3, arm, lambda: None, arm=arm, engine=engine)
            self.assertEqual([c.kwargs["nodes"] for c in run.call_args_list], [64, 1024] * 2)
            self.assertEqual(len({c.args[2] for c in pool.call_args_list}), 4)
            self.assertTrue(all(c.args[2] == book for c in run.call_args_list))
            engine.write_bytes(b"other engine")
            with self.assertRaisesRegex(ValueError, "Wrong file"):
                transfer(self.root, self.root, spec, "book", 3, arm, lambda: None, engine=engine)

    def test_supplemental_books_are_frozen_and_played_separately(self):
        folder = self.root / "suites"
        folder.mkdir()
        names = ["realistic", "balanced", "chaotic"]
        books = {}
        for name in names:
            path = folder / f"{name}.json"
            path.write_text(json.dumps([[name]] * 128))
            books[name] = dict(sha256=digest(path), families=10)
        manifest = folder / "manifest.json"
        manifest.write_text(json.dumps(dict(suites=books)))
        spec = dict(suites_sha256=digest(manifest), seeds=dict(book=[1, 2, 3]))
        pair = dict(candidate="student", archive="reference")
        with patch("benchmarks.training.rev2_confirm.run", return_value=dict(score=.55)) as run, \
                patch("benchmarks.training.rev2_confirm.aggregate",
                      return_value=dict(score=.55, grouped=dict(families=10))) as aggregate, \
                patch("builtins.print"):
            suites(self.root, spec, "book", 3, pair, lambda: None)
            self.assertEqual([c.args[2].stem for c in run.call_args_list], names)
            self.assertEqual([c.kwargs["group_plies"] for c in aggregate.call_args_list], [4, 4, 4])
            (folder / "realistic.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "realistic"):
                suites(self.root, spec, "book", 3, pair, lambda: None)
