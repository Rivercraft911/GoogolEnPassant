import os
from pathlib import Path
from unittest import TestCase, skipUnless

import numpy as np

from benchmarks.reporting import v64_stockfish as study


class StockfishTests(TestCase):
    def test_check_protocol(self):
        engine = study.games.read(study.check(study.RESULTS/"v63-secondary-book.json",
                                              study.REFERENCE))["transfer"]["stockfish-1024"]["opponent"]
        row = dict(candidate={"seed": 6411}, opponent=engine, openings_sha256="sha", cap=320,
                   rules=study.ENGINE_RULES, block_size=study.games.BLOCK, device="cpu",
                   games=4, wins=2, draws=1, losses=0, incomplete=1)
        study.verify(row, row["candidate"], engine, "sha", 2)
        for bad in (dict(candidate={}), dict(opponent=dict(engine, nodes=64)), dict(incomplete=0),
                    dict(cap=321), dict(rules="unlimited"), dict(openings_sha256="different")):
            with self.assertRaises(ValueError):
                study.verify({**row, **bad}, row["candidate"], engine, "sha", 2)

    def test_include_capped_games_and_all_opponents(self):
        a = np.array([[[0., .5], [1., 1.]]])
        b = np.array([[[.5, .5], [.5, 1.]]])
        changes = study.compare({"10": a, "30": b, "60": b, "l1": b, "pawn": a},
                                ["10", "30", "60"], ["a", "b"])
        self.assertEqual(len(changes), 9)
        self.assertEqual(changes["30-10"]["bounds"], [-.25, .25])
        self.assertEqual(changes["60-pawn"], changes["30-10"])
        self.assertEqual(changes["60-10"]["families"], 2)

    @skipUnless(os.getenv("V64_ENGINE_WORK"), "Set V64_ENGINE_WORK to replay the Stockfish games")
    def test_replay(self):
        work = Path(os.environ["V64_ENGINE_WORK"]).resolve()
        n = int(os.environ.get("V64_ENGINE_THROUGH", "30"))
        path = work/f"v64/engine-eval/book-6411-stockfish-{n}m.json"
        data = study.run(work, n)
        self.assertEqual(study.games.read(path), data)
        for budget in ("64", "1024"):
            row = data["results"][budget]
            self.assertEqual(sum(r["games"] for r in row["scores"].values()), 2560 if n == 30 else 3200)
            self.assertEqual(row["engine"]["nodes"], int(budget))
