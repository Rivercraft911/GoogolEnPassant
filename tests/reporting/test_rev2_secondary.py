"""Synthetic frozen receipts and hand-written mate records. No engines or models."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess
import numpy as np

from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import rev2_secondary as s
from benchmarks.reporting.rev2_prefix_check import filtered


class Secondary(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = self.work / "v61"
        self.enterContext(patch.object(s.matches, "DRAWS", 500))
        self.enterContext(patch.dict(s.SIZES, transfer=2))
        self.enterContext(patch.object(s.suites, "COUNT", 2))
        mate = "e2e4 e7e5 f1c4 b8c6 d1h5 g8f6".split()
        path = self.root / "openings/transfer.json"
        path.parent.mkdir(parents=True)
        save(path, ["a2a3 a7a6 b2b3 b7b6 h2h3 h7h6".split() + mate, ["c2c3", "a7a6"] + mate])
        self.transfer = digest(path)
        manifest = path.parent / "manifest.json"
        save(manifest, dict(splits=dict(transfer=dict(sha256=self.transfer, count=2))))
        self.enterContext(patch.object(s.suites, "PRIMARY", digest(manifest)))
        manifest = self.root / "suites/manifest.json"
        manifest.parent.mkdir()
        extra = {}
        for name, first in zip(s.BOOKS, ("a2a3 a7a6", "a2a4 a7a5", "a2a3 a7a5"), strict=True):
            prefix = first.split() + ["b2b3", "b7b6"]
            path = self.root / f"suites/{name}.json"
            save(path, [prefix + mate, prefix + ["h2h3", "h7h6"] + mate])
            extra[name] = dict(sha256=digest(path), count=2, families=1, largest_family=2)
        save(manifest, dict(suites=extra, primary=s.suites.PRIMARY, engine=s.suites.STOCKFISH))
        self.enterContext(patch.object(s.gate, "SUITES", digest(manifest)))
        self.contract, self.grade = self.work / "contract.json", self.work / "grade.json"
        self.protocol = dict(cap=320, device="cpu", block_size=s.matches.BLOCK, mlx="0.31.0",
                             python_chess=chess.__version__)

    def freeze(self, size="blunder"):
        self.size = size
        self.seeds = s.gate.SEEDS[size]
        params = {"blunder": 469142, "book": 982214}[size]
        backend = dict(dev_sha256="a"*64, gpu=None, mode="ordinary")
        recipe = dict(variant="echo", method="raw", blend=.8, auxiliary="none")
        labels = {}
        if size == "blunder":
            recipe.update(method="fade", label_manifest=str(self.work / "private.json"),
                          labels_sha256="b"*64, auxiliary="regret", auxiliary_weight=.25)
            labels.update(labels_sha256="b"*64, teacher_export="c"*64, auxiliary="regret", auxiliary_weight=.25)
        self.spec = dict(seeds=s.gate.SEEDS, schedule=s.gate.SCHEDULE, limits=s.gate.LIMITS,
                         manifest_sha256=s.gate.MANIFEST, suites_sha256=s.gate.SUITES,
                         snapshots=s.gate.SNAPSHOTS, openings=dict(transfer=self.transfer), releases=s.RELEASES,
                         backends={size: backend}, candidate=recipe,
                         teacher_sha256=labels.get("teacher_export", s.matches.L1))
        save(self.contract, self.spec)
        self.pin = digest(self.contract)
        files, self.players = [], {}
        dev = dict(seeds=self.seeds, positions=10_000_000, dev_sha256=backend["dev_sha256"])
        for arm, role in (("candidate", "candidate"), ("archive", "reference")):
            extra = labels if arm == "candidate" else {}
            blend = .8 if arm == "candidate" else 0.
            models = self.players[arm] = []
            for seed in self.seeds:
                weights, meta = (f"{i:064x}" for i in (len(files) + 1, len(files) + 10))
                files.append(dict(arm=arm, seed=seed, weights=weights, metadata=meta))
                model = dict(inference="rev2", size=size, variant="echo", passes=2, params=params,
                             seed=seed, positions=10_000_000, blend=blend, batch=512, steps=19540,
                             metadata_sha256=meta, weights_sha256=weights, **extra)
                if extra:
                    model.update(teacher_adjustment="fade")
                models.append(model)
            dev[role] = dict(variant="echo", params=params, blend=blend,
                             teacher_adjustment="fade" if extra else "raw",
                             weights=[m["weights_sha256"] for m in models], **extra)
        self.primary = dict(size=size, contract_sha256=self.pin, backend=backend, passed=False,
                            inputs=files, development=dev)
        save(self.grade, self.primary)
        self.rivals = s.opponents(size, dict(metadata_sha256="e"*64),
                                  dict(name="Stockfish 19", eval_file="nn-synthetic.nnue"))

    def pool(self, name, arm="candidate"):
        suite = name in s.BOOKS
        book = self.root / (f"suites/{name}.json" if suite else "openings/transfer.json")
        prefix = self.size if arm == "candidate" else self.size + "-archive"
        folder = self.root / "matches" / ("suites" if suite else "transfer") / f"{prefix}-{name}"
        paths = []
        for i, player in enumerate(self.players[arm]):
            rival = self.players["archive"][i] if suite else self.rivals[name]
            manifest = dict(candidate=player, opponent=rival, openings_sha256=digest(book), **self.protocol,
                            rules=s.ENGINE_RULES if name in s.NODES else s.RULES)
            path = folder / str(player["seed"])
            path.mkdir(parents=True)
            paths.append(path)
            save(path / "manifest.json", manifest)
            stamp = digest(path / "manifest.json")
            games = [dict(opening=j, opening_plies=len(line), line=line + ["h5f7"], result="1-0",
                          reason="CHECKMATE", candidate_white=white)
                     for j, line in enumerate(read(book)) for white in (True, False)]
            block = path / "block-000000.json"
            save(block, dict(manifest_sha256=stamp, games=games))
            save(path / "summary.json", dict(**manifest, manifest_sha256=stamp, **s.matches.summarize([games]),
                                              blocks_sha256={block.name: digest(block)}))
        s.matches.aggregate(paths, book, folder / "pooled", group_plies=4 if suite else None)
        return folder

    def test_cli_replays_all_stages_for_both_sizes_without_loading_a_player(self):
        self.enterContext(patch.object(s.matches, "load", side_effect=AssertionError("model access")))
        for size in ("blunder", "book"):
            self.contract, self.grade = self.work / f"{size}.json", self.work / f"grade-{size}.json"
            self.freeze(size)
            out = self.work / "public" / f"{size}.json"
            args = ["--work", str(self.work), "--size", size, "--contract", str(self.contract),
                    "--contract-sha256", self.pin, "--grade", str(self.grade), "--out", str(out)]
            for name in s.RIVALS:
                for arm in s.ARMS:
                    self.pool(name, arm)
            for name in s.BOOKS[:-1]:
                self.pool(name)
            with patch.object(s.matches, "blocks", side_effect=AssertionError("premature replay")):
                with self.assertRaisesRegex(FileNotFoundError, "chaotic"):
                    s.main(args)
            self.assertFalse(out.exists())
            self.pool("chaotic")
            s.main(args)
            self.assertNotIn(str(self.work), out.read_text())
            result = read(out)
            self.assertEqual(result["players"], self.players)
            self.assertEqual(result["teacher_sha256"], self.spec["teacher_sha256"])
            self.assertEqual(result["grade_sha256"], digest(self.grade))
            self.assertEqual(set(result["transfer"]), {"release", "l1", "pawn", "stockfish-64", "stockfish-1024"})
            for name, item in result["transfer"].items():
                self.assertEqual(item["opponent"], self.rivals[name])
                for arm in s.ARMS:
                    scores = item[arm]
                    self.assertEqual([scores[k] for k in s.SCORES[:5]], [12, 6, 0, 6, 0])
                    self.assertEqual(scores["observed_score_bounds"], [.5, .5])
                    self.assertEqual([x["seed"] for x in scores["by_seed"]], self.seeds)
                    self.assertEqual(scores["grouped"]["families"], 2)
                self.assertEqual(item["candidate_minus_archive"]["grouped"]["paired_bootstrap_95pct"], [0., 0.])
            self.assertEqual(set(result["suites"]), {"realistic", "balanced", "chaotic"})
            for name, row in result["suites"].items():
                folder = self.root / f"matches/suites/{size}-{name}"
                self.assertEqual(row["summary_sha256"], digest(folder / "pooled/summary.json"))
                self.assertEqual(row["grouped"]["largest"], 2)
                self.assertEqual(row["by_seed"][0]["grouped"]["paired_bootstrap_95pct"], [.5, .5])

    def test_prefix_exclusion_drops_each_seed_and_preserves_bounds(self):
        bounds = np.array([[[0., .5], [1., 1.], [.5, .5]]] * 3)
        result = filtered(bounds, [10, 10, 20], {1})
        self.assertEqual((result["removed"], result["retained"]), (1, 2))
        self.assertEqual(result["bounds"], [.25, .5])
        self.assertEqual(result["by_seed"], [[.25, .5]] * 3)
        self.assertEqual(result["grouped"]["families"], 2)
        with self.assertRaises(ValueError):
            filtered(bounds, [10, 10, 20], {3})

    def test_graded_fingerprints_and_actual_size(self):
        self.freeze()
        for key, value in (("size", "book"), ("contract_sha256", "0"*64), ("inputs", self.primary["inputs"][:-1])):
            with self.assertRaises(ValueError):
                s.identities(self.spec, self.pin, dict(self.primary, **{key: value}), self.size)
        for field, value in (("params", 982214), ("weights", ["e"*64]*3), ("teacher_export", "a"*64)):
            bad = deepcopy(self.primary)
            bad["development"]["candidate"][field] = value
            with self.assertRaises(ValueError):
                s.identities(self.spec, self.pin, bad, self.size)
        with self.assertRaisesRegex(ValueError, "contract-sha256"):
            s.report(self.work, self.contract, "0"*64, self.grade, self.size)

    def test_reject_different_opponents_seats_settings_and_openings(self):
        self.freeze()
        books = s.books(self.root, self.spec)
        for name, changes in (
                ("stockfish-1024", {"nodes": 64}), ("stockfish-64", {"binary_sha256": "f"*64}),
                ("pawn", {"weights_sha256": s.matches.L1}), ("l1", {"params": 942057}),
                ("release", {"inference": "book_echo"}), ("realistic", {"seed": 6212}),
                ("balanced", {"weights_sha256": "f"*64}), ("chaotic", {"metadata_sha256": "a"*64})):
            with self.subTest(name=name):
                folder = self.pool(name)
                suite = name in s.BOOKS
                path = folder / str(self.seeds[0]) / "manifest.json"
                row = read(path)
                row["opponent"].update(changes)
                path.write_text(json.dumps(row))
                rival = self.players["archive"] if suite else [self.rivals[name]] * 3
                with self.assertRaisesRegex(ValueError, "Different match inputs"):
                    s.pooled(folder, books[name if suite else "transfer"], self.players["candidate"], rival,
                             self.protocol, suite=suite)
        (self.root / "suites/balanced.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "digest"):
            s.books(self.root, self.spec)

    def test_reject_missing_or_stale_pool_and_wrong_block(self):
        self.freeze()
        folder = self.pool("l1", arm="archive")
        args = (folder, s.books(self.root, self.spec)["transfer"], self.players["archive"],
                [self.rivals["l1"]] * 3, self.protocol)
        pooled = folder / "pooled/summary.json"
        pooled.write_text(json.dumps(dict(read(pooled), wins=7)))
        with self.assertRaisesRegex(ValueError, "Stale"):
            s.pooled(*args)
        pooled.unlink()
        with self.assertRaises(FileNotFoundError):
            s.pooled(*args)
        self.assertFalse(pooled.exists())
        block = folder / str(self.seeds[-1]) / "block-000000.json"
        row = read(block)
        row["games"][0]["candidate_white"] = False
        block.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "seat"):
            s.pooled(*args)

    def test_wrong_seed_or_mixed_cpu_settings_rejected_before_replay(self):
        self.freeze()
        folder = self.pool("release")
        path = folder / str(self.seeds[0]) / "manifest.json"
        valid = read(path)
        args = (folder, s.books(self.root, self.spec)["transfer"], self.players["candidate"],
                [self.rivals["release"]] * 3, self.protocol)
        for changes in (dict(candidate=self.players["candidate"][1]), dict(candidate=self.players["archive"][0]),
                        dict(cap=240), dict(mlx="0.32.0"), dict(openings_sha256="e"*64)):
            path.write_text(json.dumps(dict(valid, **changes)))
            with self.assertRaisesRegex(ValueError, "Different match inputs"):
                s.pooled(*args)

    def test_caps_and_pairing_keep_both_colors_and_all_seeds_together(self):
        games = [dict(candidate_white=i % 2 == 0, result=r)
                 for i, r in enumerate(("1-0", "0-1", "0-1", "*", "1/2-1/2", "1-0"))]
        np.testing.assert_equal(s.opening_bounds(games), [[1., 1.], [0., .5], [.25, .25]])
        x = np.asarray([[[1, 1], [0, 0]], [[0, 0], [1, 1]], [[0, 1], [1, 1]]])
        y = np.asarray([[[0, 0], [1, 1]], [[1, 1], [0, 0]], [[0, 0], [0, 1]]])
        change = s.paired_change(x, y, ["a", "b"], [1, 2, 3])
        np.testing.assert_allclose(change["bounds"], [0, 1/3])
        np.testing.assert_allclose(change["grouped"]["paired_bootstrap_95pct"], [0, 1/3])
        self.assertEqual(change["by_seed"][2]["bounds"], [0., 1.])
        with self.assertRaises(ValueError):
            s.paired_change(x[:2], y[:2], ["a", "b"], [1, 2])
