"""A tiny synthetic league with one-ply matches, two families and no real players."""
from contextlib import redirect_stdout
from functools import partial
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess.engine

from benchmarks.evaluation import rev2_league as league
from benchmarks.evaluation import rev2_matches as games


class LeagueTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(league, "ROOT", self.root))
        self.enterContext(patch.object(games, "DRAWS", 500))
        self.enterContext(patch.object(games, "load", self.player))
        self.enterContext(patch.object(games, "run", partial(games.run, cap=1)))
        self.enterContext(patch.object(games, "stockfish", partial(games.stockfish, cap=1)))

        lines = ["e2e4 e7e5 f1c4 b8c6 d1h5 g8f6".split(), "e2e4 e7e5 f1c4 b8c6 d1h5 d7d6".split(),
                 "e2e4 e7e5 d1h5 d7d6 f1c4 g8f6".split()]
        self.books = self.root / "v63/openings"
        self.books.mkdir(parents=True)
        books = {}
        for book in ("screen", "final"):
            path = self.books / (book + ".json")
            games.save(path, lines if book == "screen" else lines[::-1])
            books[book] = dict(sha256=games.digest(path), families=2, categories=["x"] * 3)
        games.save(self.books / "manifest.json", dict(books=books))
        self.enterContext(patch.object(league, "OPENINGS", games.digest(self.books / "manifest.json")))
        rivals = {}
        for key in league.RIVALS:
            path = self.root / key
            path.write_bytes(key.encode())
            rivals[key] = (key, games.digest(path))
        self.enterContext(patch.object(league, "RIVALS", rivals))

        for arm in ("echo", "regret", "shuffled"):
            for seed in (1, 2):
                folder = self.root / f"{arm}-{seed}"
                folder.mkdir()
                weights = folder / "model.safetensors"
                weights.write_bytes(folder.name.encode())
                row = dict(inference="rev2", seed=seed, variant="echo", size="blunder", passes=2,
                           auxiliary=arm, params=469142, positions=4, batch=2, steps=2, warmup=1,
                           optimizer="muon", precision="bf16", mlx="test", blend=.8,
                           dev_sha256="dev", init=f"init-{seed}", shards=[dict(rows=4)],
                           curve=[dict(positions=4, step=2, order=f"order-{seed}")],
                           weights_sha256=games.digest(weights))
                games.save(folder / "model.json", row)
        self.arms = dict(regret={str(i): str(self.root / f"regret-{i}") for i in (1, 2)},
                         echo=["echo-2", "echo-1"])
        self.out = self.root / "league"

    @staticmethod
    def player(path):
        # The control permits a capped game as White. The challenger mates on the first seed.
        if path.name == "model.safetensors":
            info = games.read(path.with_suffix(".json"))
            info["metadata_sha256"] = games.digest(path.with_suffix(".json"))
            mate = path.parent.name == "regret-1"
        else:
            info = dict(weights_sha256=games.digest(path))
            mate = True

        def choose(boards):
            return [board.parse_uci("h5f7" if mate else "a2a3") for board in boards]

        return choose, info

    def play(self, *args):
        arms = self.root / "arms.json"
        arms.write_text(json.dumps(self.arms))
        league.main(["--work", str(self.root), "--arms", str(arms),
                     "--control", "echo", "--out", str(self.out), *args])

    def test_audited_extra_book_requires_separate_families(self):
        folder = self.root / "v63/extra"
        folder.mkdir()
        games.save(folder / "manifest.json", {})
        games.save(folder / "book.json", games.read(self.books / "screen.json")[:1])
        report = dict(replayed=1, engine_flips=0, overlaps=0, training_rows=10_000_000,
                      repeated_engine_scores=2, unique_prefix_branch_root=3,
                      book=games.digest(folder / "book.json"), manifest=games.digest(folder / "manifest.json"))
        games.save(folder / "verification.json", report)
        with patch.object(league, "EXTRA_AUDIT", games.digest(folder / "verification.json")):
            self.play("--stage", "pawn", "--book", "extra", "--dry-run")
            self.assertFalse(self.out.exists())
            (folder / "book.json").write_text("[]")
            with self.assertRaises(ValueError):
                league.opening_book(self.root, "extra")
        (folder / "book.json").unlink()
        (folder / "verification.json").unlink()
        games.save(folder / "book.json", games.read(self.books / "screen.json")[:2])
        report.update(replayed=2, repeated_engine_scores=4, unique_prefix_branch_root=6,
                      book=games.digest(folder / "book.json"))
        games.save(folder / "verification.json", report)
        with patch.object(league, "EXTRA_AUDIT", games.digest(folder / "verification.json")):
            with self.assertRaisesRegex(ValueError, "families"):
                league.opening_book(self.root, "extra")

    def test_primary_extra_pairs_and_resume(self):
        self.arms["shuffled"] = ["shuffled-1", "shuffled-2"]
        opts = ("--stage", "primary", "--pair", "regret", "shuffled")
        self.play(*opts, "--dry-run")
        self.assertFalse(self.out.exists())
        (self.root / "pawn").unlink()
        self.play(*opts)
        request = games.read(self.out / "request.json")
        self.assertEqual(request["book"], "screen")
        report = games.read(self.out / "primary.json")
        self.assertEqual(report["seeds"], [1, 2])
        self.assertCountEqual(report["scores"], ["regret-vs-echo", "shuffled-vs-echo", "regret-vs-shuffled"])
        score = report["scores"]["regret-vs-echo"]
        self.assertEqual((score["games"], score["incomplete"]), (12, 9))
        self.assertEqual(score["by_seed"], [[.5, 1.], [0., 1.]])
        self.assertEqual(score["bounds"], [.25, 1.])
        self.assertEqual(score["grouped"]["families"], 2)
        with patch.object(games.arena, "play", side_effect=AssertionError("Replayed saved game")):
            self.play(*opts)
        with self.assertRaisesRegex(ValueError, "Different existing"):
            self.play(*opts, "--book", "final")
        with self.assertRaisesRegex(ValueError, "original pairings"):
            self.play("--stage", "primary")

    def test_default_resumes_partial_stage_and_rejects_modified_block(self):
        original = games.arena.play
        with patch.object(games.arena, "play") as play:
            def interrupt(*args, **kwargs):
                if play.call_count == 2:
                    raise InterruptedError
                return original(*args, **kwargs)
            play.side_effect = interrupt
            with self.assertRaises(InterruptedError):
                self.play()
        self.assertFalse((self.out / "primary.json").exists())
        with patch.object(games.arena, "play", wraps=original) as play:
            self.play()
            self.assertEqual(play.call_count, 9)
        self.assertTrue((self.out / "primary.json").exists())
        self.assertTrue((self.out / "rivals.json").exists())
        self.assertFalse((self.out / "stockfish.json").exists())
        path = self.out / "regret-vs-echo/1/block-000000.json"
        path.write_text(json.dumps(dict(games.read(path), manifest_sha256="changed")))
        with self.assertRaisesRegex(ValueError, "Wrong inputs"):
            self.play()

    def test_paired_rival_deltas_and_stockfish(self):
        with patch("chess.engine.SimpleEngine.popen_uci") as uci:
            engine = uci.return_value.__enter__.return_value
            engine.id = {"name": "Stockfish 19"}
            engine.options["EvalFile"].default = "net"
            engine.play.side_effect = lambda b, *a, **kw: chess.engine.PlayResult(b.parse_uci("h5f7"), None)
            self.play("--stage", "rivals", "--book", "final", "--stockfish")
            self.assertEqual(uci.call_count, 4)
            self.assertEqual({call.args[1].nodes for call in engine.play.call_args_list}, {64})
        self.assertFalse((self.out / "primary.json").exists())
        for stage, rival in (("rivals", "l1"), ("rivals", "pawn"), ("stockfish", "stockfish64")):
            scores = games.read(self.out / (stage + ".json"))["scores"]
            gain = scores["regret-vs-" + rival]["gain_vs_control"]
            self.assertEqual(gain["by_seed"], [[0., .5], [-.5, .5]])
            self.assertEqual(gain["bounds"], [-.25, .5])
            self.assertEqual(gain["grouped"]["paired_bootstrap_95pct"], [-.25, .5])
            self.assertEqual(gain["grouped_by_seed"][1]["families"], 2)
            self.assertNotIn("gain_vs_control", scores["echo-vs-" + rival])

    def test_reject_unmatched_inputs_before_play(self):
        for name, arms in (("pawn", ["echo-2", "echo-1"]), ("../bad", []),
                           ("regret", ["echo-1", "echo-1"]),
                           ("regret", {"1": "regret-2", "2": "regret-1"})):
            with self.subTest(name=name), self.assertRaises(ValueError):
                league.roster({**self.arms, name: arms}, "echo")
        with self.assertRaisesRegex(ValueError, "pairing"):
            self.play("--pair", "echo", "regret")
        path = self.root / "regret-2/model.json"
        row = games.read(path)
        path.write_text(json.dumps(dict(row, variant="feedback")))
        with self.assertRaisesRegex(ValueError, "recipes"):
            self.play()
        row["curve"][0]["order"] = "wrong"
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "order"):
            self.play()
        self.assertFalse(self.out.exists())

    def test_early_partial_pairs_wait_for_full_roster_before_aggregation(self):
        folder = self.root / "regret-2"
        folder.rename(self.root / "pending")
        with self.assertRaises(FileNotFoundError):
            self.play()
        self.play("--stage", "primary", "--ready")
        self.assertTrue((self.out / "regret-vs-echo/1/summary.json").exists())
        self.assertFalse((self.out / "regret-vs-echo/2").exists())
        self.assertFalse((self.out / "primary.json").exists())
        self.assertFalse((self.out / "request.json").exists())
        with patch.object(games.arena, "play", side_effect=AssertionError("Repeated early game")):
            self.play("--stage", "primary", "--ready")
        (self.root / "pending").rename(folder)
        self.play("--stage", "primary", "--ready")
        self.assertEqual(games.read(self.out / "primary.json")["scores"]["regret-vs-echo"]["games"], 12)

    def test_selection_binds_each_panel_and_both_seed_receipts(self):
        from benchmarks.reporting.rev2_selection import assemble, stamp
        panels = self.root / "v63/dev-results/check-regret"
        panels.mkdir(parents=True)
        ids, metrics = {}, {}
        for role, arm in (("candidate", "regret"), ("reference", "echo")):
            ids[role], metrics[role] = [], []
            for seed in (1, 2):
                path = self.root / f"{arm}-{seed}/model.json"
                row = dict(games.read(path), train_s=2., dev=dict(hits=1), snapshots=[])
                path.write_text(json.dumps(row))
                ids[role].append(stamp(row))
                metrics[role].append(dict(metadata=stamp(row), seed=seed))
        protocol = dict(device="cpu")
        games.save(panels / "inputs.json", dict(protocol=protocol, **ids))
        games.save(panels / "report.json", dict(protocol=protocol, players=metrics, paired={"wins": 1}))
        self.play("--stage", "primary")
        args = self.root, self.root / "arms.json", "echo", self.out, "screen", ["primary"], "check"
        summary = assemble(*args)
        self.assertEqual(summary["families"], 2)
        self.assertEqual(summary["scores"]["regret-vs-echo"]["incomplete"], 9)
        self.assertEqual(summary["players"]["regret"]["panels"]["paired"]["wins"], 1)
        ids["reference"].reverse()
        original = (panels / "inputs.json").read_bytes()
        (panels / "inputs.json").write_text(json.dumps(dict(protocol=protocol, **ids)))
        with self.assertRaisesRegex(ValueError, "identity"):
            assemble(*args)
        (panels / "inputs.json").write_bytes(original)
        (self.out / "regret-vs-echo/1/summary.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Modified seed"):
            assemble(*args)

    def test_growth_direct_publishes_and_replays_the_final_book(self):
        from benchmarks.reporting import rev2_growth as growth
        players, stamps, seeds = league.roster(self.arms, "echo")

        def inputs(*args):
            arm = "regret" if args[1].endswith("-5m") else "echo"
            return None, dict(seeds=seeds), {"echo": players[arm]}, {"echo": stamps[arm]}

        with (patch.object(growth, "league_data", inputs), patch.object(growth, "link"),
              patch.object(growth, "ARMS", ("echo",))):
            direct = growth.run(self.root, self.out, "book", "direct", 1)
        self.assertEqual(direct["echo-vs-echo_5m"]["games"], 12)
        book, fingerprint, families = league.opening_book(self.root, "final")
        request = games.read(self.out / "inputs.json")
        self.assertEqual(request["openings_sha256"], fingerprint)
        self.assertEqual(growth.verify_direct(self.out, request, families, [("echo", "echo_5m")]), direct)

    def test_growth_pairs_openings_and_rejects_a_changed_result(self):
        from benchmarks.reporting import rev2_growth as growth
        self.play("--stage", "primary")
        key = "regret-vs-echo"
        request = games.read(self.out / "request.json")
        raw = games.read(self.out / "primary.json")["scores"][key]
        record = growth.metric(self.out, key, raw, request)
        path = self.out / "direct.json"
        games.save(path, {key: record})
        families = league.opening_book(self.root, "screen")[2]
        args = self.out, request, families, [("regret", "echo")]
        self.assertEqual(growth.verify_direct(*args), {key: record})
        summary = dict(seeds=request["seeds"], scores={key: record})
        change = growth.movement([self.out] * 2, [summary] * 2, key, families)["change"]
        # Equal reports with 9/12 capped games still allow a wide difference.
        self.assertEqual(change["bounds"], [-.75, .75])
        path.write_text(json.dumps({key: dict(record, wins=0)}))
        with self.assertRaisesRegex(ValueError, "Changed direct"):
            growth.verify_direct(*args)

    def test_absent_control_seed_never_plays_or_pools(self):
        (self.root / "echo-1").rename(self.root / "pending")
        self.play("--stage", "rivals", "--ready")
        self.assertTrue((self.out / "regret-vs-pawn/2/summary.json").exists())
        self.assertFalse((self.out / "regret-vs-pawn/1").exists())
        self.assertFalse((self.out / "rivals.json").exists())

    def test_early_snapshot_order_and_stop(self):
        from benchmarks.reporting.rev2_selection import checkpoint
        folder = self.root / "echo-1"
        meta = folder / "model.json"
        row = games.read(meta)
        note = dict(row, schedule_positions=8, schedule_steps=4, dev=dict(hits=2))
        del note["curve"]
        child = folder / "at-4"
        child.mkdir()
        games.save(child / "model.json", note)
        (child / "model.safetensors").write_bytes((folder / "model.safetensors").read_bytes())
        row.update(positions=8, steps=4, train_s=17)
        row["curve"][0].update(snapshot_sha256=games.digest(child / "model.json"),
                               train_s=7, dev=note["dev"])
        row["curve"].append(dict(positions=8, step=4, train_s=10))
        meta.write_text(json.dumps(row))
        self.assertEqual(league.model(child)[0]["curve"], row["curve"][:1])
        record = checkpoint(child)
        self.assertEqual(record["training_s"], 7)
        self.assertEqual(record["parent"], games.digest(meta))
        meta.write_text(json.dumps(dict(row, steps=5)))
        with self.assertRaisesRegex(ValueError, "parent schedule"):
            checkpoint(child)
        meta.write_text(json.dumps(row))
        (child / "model.json").write_text(json.dumps(dict(note, blend=.5)))
        with self.assertRaisesRegex(ValueError, "Snapshot"):
            league.model(child)
        self.out.mkdir()
        (self.out / "STOP").touch()
        with self.assertRaises(InterruptedError):
            self.play()
