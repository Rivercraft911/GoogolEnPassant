from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import chess
import mlx.core as mx
import numpy as np

from benchmarks.selfplay.echo3 import generate, policy
from benchmarks.training.echo3 import ARMS, load_student, run
from gep.models.backbone import count_params
from gep.models.echo import EchoModel
from gep.training.core import digest, save_json


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.parent = self.tmp / "base.safetensors"
        model = EchoModel()
        model.save_weights(str(self.parent))
        save_json(self.parent.with_suffix(".json"), dict(
            model="echo", seen=1, params=count_params(model), weights_sha256=digest(self.parent)))

    def test_complete_continuations_tail_update_and_reload(self):
        # Two different imminent mates and a repetition. Force the known
        # continuations after generation to exercise deterministic supervision.
        lines = [("f2f3 e7e5 g2g4 d8h4", "0-1"),
                 ("e2e4 e7e5 f1c4 b8c6 d1h5 g8f6 h5f7", "1-0"),
                 ("g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1", "1/2-1/2")]
        book = self.tmp / "openings.json"
        save_json(book, [dict(uci=line.split()[:2]) for line, _ in lines])
        play = self.tmp / "play"
        manifest = generate(self.parent, book, play, reserve=1, cap=1)
        self.assertEqual(manifest["results"], {"*": 4})
        generated = json.loads((play / "games.json").read_text())
        for game in generated:
            self.assertEqual(len(game["line"]), 3)
        replay = [dict(line=line.split(), result=score, opening_plies=2)
                  for line, score in lines]
        save_json(play / "games.json", replay)
        manifest.update(games_sha256=digest(play / "games.json"), sampled_games=len(replay))
        save_json(play / "manifest.json", manifest)
        out = self.tmp / "fit"
        with redirect_stdout(StringIO()):
            report = run(self.parent, play, out, holdout=1, batch=4)
        self.assertEqual(report["training"]["games"], 2)
        self.assertEqual(report["dev"]["games"], 1)
        self.assertEqual(report["initial"]["changed"], 0)
        for arm in ARMS:
            net, info = load_student(out / f"{arm}.safetensors")
            self.assertEqual(info["fit"]["steps"], (report["training"]["decisions"] + 3) // 4)
            self.assertIs(net.recurrent, arm != "reset")
            self.assertTrue(np.isfinite(report["arms"][arm]["dev"]["wdl_ce"]))
            board = chess.Board()
            self.assertIn(policy(net)([board])[0], board.legal_moves)
        path = out / "reset.safetensors"
        save_json(path.with_suffix(".json"), {**info, "arm": "reset", "weights_sha256": digest(path)})
        with self.assertRaisesRegex(ValueError, "checkpoint record"):
            load_student(path)

    def test_invalid_sampling_temperature(self):
        for t in [-1, np.inf, np.nan]:
            with self.assertRaises(ValueError):
                policy(None, temperature=t)
