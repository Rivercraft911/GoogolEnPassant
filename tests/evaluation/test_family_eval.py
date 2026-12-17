from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import chess.pgn
import mlx.core as mx

from benchmarks.evaluation import family_eval, family_play
from benchmarks.selfplay.verify_half_arena import Reader, replay
from benchmarks.training.scale_screen import MODELS
from gep.models.backbone import count_params
from gep.training.core import digest


class FamilyEvalTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def checkpoint(self, name):
        model = MODELS[name]()
        path = self.root / f"{name}.safetensors"
        model.save_weights(str(path))
        record = dict(model=name, weights=digest(path), positions=256, params=count_params(model))
        path.with_suffix(".json").write_text(json.dumps(record))
        return path, record

    def test_family_play_checks_identity_before_ranking(self):
        path, record = self.checkpoint("book_staged")
        output = StringIO()
        with redirect_stdout(output):
            family_play.main([str(path), "--top", "20"])
        moves = [row.split() for row in output.getvalue().splitlines()[1:]]
        self.assertEqual({move[0] for move in moves}, {m.uci() for m in chess.Board().legal_moves})
        self.assertAlmostEqual(sum(float(m[2]) for m in moves), 1, delta=1e-5)

        path.with_suffix(".json").write_text(json.dumps({**record, "weights": "bad"}))
        with patch("sys.stderr", new_callable=StringIO) as err, self.assertRaises(SystemExit):
            family_play.main([str(path)])
        self.assertIn("digest mismatch", err.getvalue())

    def test_staged_prefix_uses_recorded_inference(self):
        path, record = self.checkpoint("once")
        marker = path.with_suffix(".json")
        marker.write_text(json.dumps(dict(model="staged", inference="once", seen=256,
                                          weights=path.name, weights_sha256=record["weights"],
                                          params=record["params"])))
        model, info = family_eval.load_checkpoint(path)
        self.assertEqual((model.passes, info["inference"], info["seen"]), (1, "once", 256))
        with self.assertRaisesRegex(ValueError, "checkpoint uses once"):
            family_eval.load_checkpoint(path, "echo")

    def test_rev2_player_preserves_variant_and_passes(self):
        from benchmarks.models.rev2 import build
        model = build("blunder", "repeat")
        path = self.root / "repeat.safetensors"
        model.save_weights(str(path))
        record = dict(inference="rev2", size="blunder", variant="repeat", passes=3,
                      params=count_params(model), weights_sha256=digest(path), positions=65536)
        path.with_suffix(".json").write_text(json.dumps(record))
        restored, info = family_eval.load_checkpoint(path, "rev2")
        self.assertEqual((restored.passes, info["variant"], info["seen"]), (3, "repeat", 65536))
        with self.assertRaisesRegex(ValueError, "checkpoint uses rev2"):
            family_eval.load_checkpoint(path, "echo")
        with redirect_stdout(StringIO()) as text:
            family_play.main([str(path), "--top", "3"])
        self.assertEqual(len(text.getvalue().splitlines()), 4)
        path.with_suffix(".json").write_text(json.dumps(dict(record, passes=2)))
        with self.assertRaisesRegex(ValueError, "metadata"):
            family_eval.load_checkpoint(path)

    def test_wrong_metadata_and_swapped_weights(self):
        path, record = self.checkpoint("staged")
        self.assertEqual(family_eval.load_checkpoint(path)[0].passes, 2)
        for change, reason in [({"model": None}, "policy"), ({"params": 1}, "count"),
                               ({"model": "echo", "inference": "once"}, "conflicts"),
                               ({"positions": 0}, "position"), ({"weights": "bad"}, "digest")]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, reason):
                path.with_suffix(".json").write_text(json.dumps({**record, **change}))
                family_eval.load_checkpoint(path)

    def test_rating_boundaries_and_full_lines(self):
        def play_e5(pieces, aux, moves, legal):
            choice = (moves[..., 0] == chess.E2) & (moves[..., 1] == chess.E4)
            return mx.where(legal, choice, -1e9), None, None

        rows = [dict(FEN=chess.STARTING_FEN, Moves=moves, Rating=str(rating))
                for rating, moves in ((1599, "e2e4 e7e5"), (1600, "e2e4 e7e5 g1f3 b8c6"),
                                      (2000, "e2e4 e7e5"))]
        result = family_eval.score_puzzles(play_e5, rows)
        self.assertEqual((result["first"], result["solved"]), (3, 2))
        self.assertEqual(result["hard"], dict(min_rating=1600, total=2, solved=1))
        self.assertEqual(result["expert"], dict(min_rating=2000, total=1, solved=1))

    def test_combined_cli_replays_both_colors(self):
        candidate, _ = self.checkpoint("book_hinge")
        opponent, _ = self.checkpoint("once")
        book, csv, out = self.root / "book.json", self.root / "puzzles.csv", self.root / "run"
        line = ["e2e4"]
        book.write_text(json.dumps([dict(uci=line)]))
        csv.write_text("fixture")
        rows = [dict(FEN=chess.STARTING_FEN, Moves="e2e4 e7e5", Rating="1700")]
        with patch.object(family_eval.puzzles, "read_puzzles", return_value=rows), redirect_stdout(StringIO()):
            family_eval.main(["--weights", str(candidate), "--opponent", str(opponent),
                              "--openings", str(book), "--pairs", "1", "--cap", "1",
                              "--puzzles", str(csv), "--out", str(out)])
        report = json.loads((out / "report.json").read_text())
        self.assertEqual(report["puzzles"]["hard"]["total"], 1)
        self.assertEqual(report["match"]["games"], 2)
        self.assertIsNone(report["match"]["score"])
        self.assertEqual(report["match"]["pgn_sha256"], digest(out / "games.pgn"))
        with (out / "games.pgn").open() as stream:
            for white in (False, True):
                game = chess.pgn.read_game(stream, Visitor=Reader)
                self.assertEqual(game.headers["White" if white else "Black"], "candidate-book_hinge")
                self.assertEqual(replay(game, line, 1, white, "paired game")[2], "PLY_LIMIT")
            self.assertIsNone(chess.pgn.read_game(stream))
