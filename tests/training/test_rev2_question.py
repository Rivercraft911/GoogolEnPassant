from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.selfplay import rev2_question as q
from benchmarks.training import rev2_question as study
from tests.selfplay.test_rev2_pairs import captures


def player(index):
    return lambda boards: [list(b.legal_moves)[index] for b in boards]


class QuestionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_match_both_origins_to_one_frozen_parent_and_fixed_l1(self):
        work = self.folder / "work"
        parent = work / "v61/runs/confirm/blunder-candidate-6211/model.safetensors"
        parent.parent.mkdir(parents=True)
        parent.write_bytes(b"student")
        study.save(parent.with_suffix(".json"), dict(weights_sha256=study.digest(parent)))
        teacher = work / "v23/kilroy/weights.safetensors"
        teacher.parent.mkdir(parents=True)
        teacher.write_bytes(b"teacher")
        reserved = work / "v61/data/challenge"
        reserved.mkdir(parents=True)
        study.save(reserved / "input.json", dict(excluded={"openings/blunder.json": "reserved"}))
        study.save(reserved / "manifest.json", dict(input=study.digest(reserved / "input.json")))
        self.enterContext(patch.object(q, "SOURCE", study.digest(reserved / "manifest.json")))
        releases = {}
        for key in study.RELEASES:
            path = work.parent / f"releases/v1.0.0/{key}.safetensors"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(key.encode())
            releases[key] = study.digest(path)
        self.enterContext(patch.object(study, "RELEASES", releases))
        self.enterContext(patch.object(study.matches, "L1", study.digest(teacher)))
        inputs = self.enterContext(patch.object(study.gate, "inputs", return_value=([], None, [], "")))
        fit = self.enterContext(patch.object(study.gate, "check_fit"))
        for source, identity in (("l1", {}), ("bt4", dict(teacher_export="bt4"))):
            contract = work / f"{source}.json"
            study.save(contract, dict(backends={}, releases=releases, candidate=dict(blend=.8),
                                      openings={"blunder": "reserved"},
                                      teacher_sha256=identity.get("teacher_export", study.digest(teacher))))
            with patch.object(study.gate, "locked_teacher", return_value=identity):
                _, _, _, design = study.frozen(work, contract, study.digest(contract))
            self.assertEqual(design["origin"], source)
            self.assertEqual(design["teacher_sha256"], study.digest(teacher))
            self.assertEqual(fit.call_args.args[3:6], ("blunder", 6211, "candidate"))
            self.assertEqual(fit.call_args.args[-1], identity)
            self.assertFalse(inputs.call_args.kwargs["verify_book"])
            with self.assertRaises(ValueError):
                study.frozen(work, contract, "wrong")

    def test_balanced_selection_sharded_resume_and_replay(self):
        _, games, _ = q.pairs.generate(dict(book=captures, blunder=captures), 2, 22, 8, set())
        pool = [dict(game=g["game"], line=g["root"]) for g in games]
        for deny, hits in (({q.key_at(pool[0]["line"], 10)}, set()),
                           (set(), {q.pairs.placement(q.history(pool[0]))})):
            with self.assertRaisesRegex(ValueError, "stratum"):
                q.choose(pool, deny, hits, player(0), player(1), lambda: None)
        parent = self.folder / "student"
        parent.write_bytes(b"parent")
        rivals = dict(book=1, blunder=2)
        out = self.folder / "study"
        design = dict(origin="bt4", student_sha256=study.digest(parent), teacher_sha256=study.matches.L1)
        self.enterContext(patch.object(study, "frozen", return_value=(parent, 3, rivals, design)))
        self.enterContext(patch.object(q, "reserve", return_value=(pool, set(), set(), {})))
        self.enterContext(patch.object(study.matches, "load", side_effect=[(player(0),), (player(1),)]))
        self.enterContext(patch.object(q, "actor", return_value=captures))

        def stage(name, lane=0, lanes=1):
            study.execute(self.folder, None, "", out, name, [], lane, lanes)

        stage("select")
        stage("play", 1, 2)
        with self.assertRaises(FileNotFoundError):
            stage("pack")
        stage("play", 0, 2)
        with patch.object(q, "simulate", side_effect=AssertionError("replayed a finished job")):
            stage("play")
            stage("verify")
            stage("pack")
            stage("pack")
        with np.load(out / "outcomes.npz") as data:
            self.assertEqual(data["terminal"].shape, (2, 4, 2, 2))
            self.assertEqual(sum(data["late"]), 1)
            self.assertNotIn("scores", data)
            self.assertEqual(set(data["game"]), {g["game"] for g in pool})
        path = next((out / "draws").glob("*.json"))
        record = study.read(path)
        cases = study.read(out / "cases.json")
        child = q.history(cases[0])
        child.push_uci(cases[0]["moves"][0])
        with self.assertRaisesRegex(ValueError, "Protected"):
            q.replay(cases, record["games"], {q.pairs.placement(child)})
        record["games"][0]["points"][0][0] = -1
        path.write_text(json.dumps(record))
        for name in ("play", "verify", "pack"):
            with self.assertRaises(ValueError):
                stage(name)
        record["games"][0] = dict(game=cases[0]["game"], omitted="branch_cap")
        path.write_text(json.dumps(record))
        path.with_suffix(".verified").unlink()
        stage("verify")
        with self.assertRaisesRegex(ValueError, "balanced"):
            stage("pack")

    def test_swapped_rival_contrast_and_ties(self):
        outcomes = np.array([[[0., 1.], [1., 0.]], [[0., 1.], [0., 0.]]])
        results = q.effects(np.repeat(outcomes[:, None], 4, axis=1),
                            np.array([1, 0]), np.array([False, True]))
        effect = results["terminal_4_vs_l1"]
        self.assertEqual((effect["other"], effect["late"], effect["points"]), (-.5, .25, -.125))
        self.assertEqual(results["student_vs_l1"]["points"], .25)

    def test_controls_match_the_correct_seeds_and_keep_caps_bounded(self):
        parent = self.folder / "model.safetensors"
        meta = dict(inference="rev2", size="blunder", variant="echo", passes=2, params=469142,
                    weights_sha256="p")
        study.save(parent.with_suffix(".json"), meta)
        for seed in study.SEEDS:
            order = np.random.default_rng(seed).permutation(128).astype(np.int32)
            for arm in ("outcome", "imitate", "reverse"):
                path = self.folder / f"blunder-{arm}-{seed}/model.safetensors"
                path.parent.mkdir()
                path.write_text(str(path))
                row = dict(meta, weights_sha256=study.digest(path), arm=arm, seed=seed, parent_sha256="p",
                           train_sha256="train", proposal_sha256=study.matches.L1, steps=2,
                           positions=128, batch=64, rate=.00003, optimizer="adam", precision="fp32",
                           mlx="test", order=hashlib.sha256(order.tobytes()).hexdigest())
                study.save(path.with_suffix(".json"), row)
        args = (self.folder, parent, dict(retained=128, sha256="train"), "test")
        models = study.updates(*args)
        games = dict(study.matchups(models, parent, "l1"))
        self.assertEqual(sum(map(len, games.values())), 13)
        scores = {k: np.full((len(v), 2, 2), .5) for k, v in games.items()}
        scores["outcome_l1"][:, 0] = 1.
        scores["parent_l1"][0, 1] = [0., 1.]
        diff = study.contrasts(scores, ["a", "a"])
        self.assertEqual(diff["outcome_l1_minus_parent_l1"]["bounds"], [0., .5])
        self.assertEqual(diff["outcome_l1_minus_imitate_l1"]["bounds"], [.25, .25])
        path.with_suffix(".json").write_text(json.dumps(dict(row, order="changed")))
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            study.updates(*args)

    def test_stop_before_any_io_and_invalid_lane(self):
        args = (self.folder, None, "", self.folder, "fit")
        with self.assertRaises(ValueError):
            study.execute(*args, [], 1, 2)
        (self.folder / "STOP").touch()
        with self.assertRaises(InterruptedError):
            study.execute(*args, [], 0, 1)

    def test_transfer_replays_color_swaps_and_refuses_a_different_parent(self):
        suites = self.folder / "v61/suites"
        suites.mkdir(parents=True)
        src = suites / "toy.json"
        study.save(src, ["a2a3 a7a6 b2b3 b7b6".split()])
        meta = suites / "manifest.json"
        study.save(meta, dict(suites=dict(toy=dict(sha256=study.digest(src)))))
        self.enterContext(patch.object(study, "BOOKS", ("toy",)))
        self.enterContext(patch.object(study, "COUNT", 1))
        self.enterContext(patch.object(study, "SUITES", study.digest(meta)))
        self.enterContext(patch.object(study.matches, "DRAWS", 500))

        def scripted(boards):
            moves = "f2f3 e7e5 g2g4 d8h4".split()
            return [b.parse_uci(moves[b.ply() - 4]) for b in boards]

        def fixture(name):
            path = self.folder / name
            path.write_text(name)
            return path

        def load(path):
            return scripted, dict(weights_sha256=study.digest(path))

        models = {(a, s): fixture(f"{a}-{s}") for a in ("outcome", "imitate", "reverse")
                  for s in study.SEEDS}
        parent = fixture("parent")
        args = self.folder, self.folder, models, parent, fixture("teacher"), "source"
        with patch.object(study.matches, "load", side_effect=load):
            for lane in (1, 0):
                study.transfer(*args, "matches", lane, 2, lambda: None)
        study.transfer(*args, "grade", 0, 1, lambda: None)
        report = study.read(self.folder / "toy.json")
        self.assertEqual(report["scores"]["outcome_l1"]["bounds"], [.5, .5])
        self.assertEqual(report["contrasts"]["outcome_l1_minus_parent_l1"]["bounds"], [0., 0.])
        parent.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "Different transfer players"):
            study.transfer(*args, "grade", 0, 1, lambda: None)
