from contextlib import redirect_stdout
from functools import partial
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.data import rev2_labels as labels, rev2_release_cache as cache
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.training import rev2_release_budget as budget


class ReleaseBudget(unittest.TestCase):
    def test_preview_and_stop_touch_no_training_or_evaluation_files(self):
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            root = Path(temp)
            path = root / 'contract.json'
            save(path, dict(candidate=dict(variant='feedback', auxiliary='regret', blend=.8, method='raw',
                                           label_manifest='/missing/bt4.json')))
            cli = ['--work', temp, '--contract', str(path), '--contract-sha256', digest(path)]
            for stage in budget.STAGES:
                budget.main([stage, *cli])
            self.assertEqual(list(root.iterdir()), [path])
            with self.assertRaises(ValueError):
                budget.main(['book-panels', *cli[:-1], '0' * 64])
            stop = root / 'v63/control/STOP'
            stop.parent.mkdir(parents=True)
            stop.touch()
            with self.assertRaises(SystemExit), patch.object(budget, 'execute') as called:
                budget.main(['holy-fit', *cli, '--execute'])
            called.assert_not_called()

    def test_schedules(self):
        holy, book = map(budget.schedule, ['holyhell', 'book'])
        self.assertEqual((holy['positions'], holy['seed'], holy['order_seed'], budget.steps(holy)),
                         (1_000_000, 6231, 6231, 1954))
        self.assertEqual((book['positions'], book['seed'], book['order_seed'], budget.steps(book)),
                         (30_000_000, 2701, 27000, 58620))
        self.assertTrue(all(s['batch'] == 512 and s['warmup'] == 256 for s in [holy, book]))
        self.assertEqual(budget.plan_for('book-fit', {'label_manifest': 'bt4.json'})['extra_bt4_rows'], 20_000_000)

    def test_fade_uses_only_the_required_extra_l1_labels(self):
        import mlx.core as mx
        mx.set_default_device(mx.cpu)
        self.assertEqual(budget.l1_extension(dict(blend=.8, method='fade')), list(range(20, 45)))
        self.assertEqual(budget.l1_extension(dict(blend=.8, method='raw')), list(range(20, 60)))
        self.assertFalse(budget.l1_extension(dict(blend=1, label_manifest='bt4.json')))

    def test_architectures_and_discarded_head_share_real_initialization(self):
        import mlx.core as mx
        mx.set_default_device(mx.cpu)
        from benchmarks.models.rev2 import SPRINT, build

        for size in ('book', 'holyhell'):
            plan = budget.schedule(size)
            ref = budget.initial(partial(build, size, 'echo'), plan['seed'])
            for variant in SPRINT:
                with self.subTest(size=size, variant=variant):
                    recipe = dict(variant=variant, auxiliary='regret')
                    info = budget.fit_initial(recipe, plan, ref)
                    base = budget.initial(partial(build, size, variant), plan['seed'])
                    self.assertEqual(info, base)
            with self.assertRaises(ValueError):
                budget.fit_initial(dict(variant='echo'), plan, dict(common='0' * 64))

    def test_source_and_teacher_extension_resume_without_relabeling(self):
        def source(_, i):
            return {k: np.full((2, 4), i + j, np.uint8) for j, k in enumerate(cache.cache.FIELDS)}

        def record(i, path, shard, export):
            return dict(file=f'bt4-{i:02}.npz', rows=2, sha256=digest(path), export=export,
                        source_sha256=shard['sha256'], seconds=.01)

        with TemporaryDirectory() as temp, patch.object(cache.cache, 'BLOCK', 2), redirect_stdout(StringIO()):
            root = Path(temp)
            base, extension = root / 'frozen', root / 'source'
            base.mkdir()
            prefix = []
            for i in range(cache.PREFIX):
                name = f'shard{i:02}.npz'
                np.savez(base / name, **source(None, i), teacher=np.zeros((2, 4)))
                prefix.append(dict(file=name, rows=2, sha256=digest(base / name)))
            path = base / 'manifest.json'
            save(path, dict(dev='original', shards=prefix))
            with patch.object(cache.cache, 'source', side_effect=source) as loader, patch.object(cache.cache, 'blocked', return_value=set()):
                doc = cache.extend(root, extension, path, l1_shards=[], check=lambda: None)
                self.assertEqual(loader.call_count, 60)
                self.assertEqual(cache.extend(root, extension, path, l1_shards=[], check=lambda: None), doc)
                self.assertEqual(loader.call_count, 60)
            self.assertTrue((base / prefix[0]['file']).samefile(extension / prefix[0]['file']))
            with np.load(extension / 'shard20.npz') as shard:
                self.assertNotIn('teacher', shard.files)
            swapped = dict(doc, shards=[doc['shards'][1], doc['shards'][0], *doc['shards'][2:]])
            with self.assertRaises(ValueError):
                cache.check_manifest(swapped, read(path))

            export = next(iter(labels.EXPORTS))
            original = base / 'bt4.json'
            old = []
            for i, shard in enumerate(prefix):
                label = base / f'bt4-{i:02}.npz'
                label.write_bytes(f'frozen {i}'.encode())
                old.append(record(i, label, shard, export))
            labels.publish(original, export, old, prefix)

            def labeler(_, archive, shard, pending, **kwargs):
                i = int(archive.stem.removeprefix('shard'))
                pending.write_bytes(f'extension {i}'.encode())
                return record(i, pending, shard, export)

            kwargs = dict(batch=4, check=lambda: None)
            manifest = extension / 'manifest60.json'
            folder = root / 'new-labels'
            with (patch.object(cache, 'bt4_cpu', return_value=(object(), {'changed': 0}, {})) as parity,
                  patch.object(labels, 'label', side_effect=labeler) as labeler_):
                info = cache.extend_bt4(root, folder, manifest, original, **kwargs)
                self.assertEqual((parity.call_count, labeler_.call_count), (1, 40))
                self.assertEqual(cache.extend_bt4(root, folder, manifest, original, **kwargs), info)
                self.assertEqual((parity.call_count, labeler_.call_count), (1, 40))
            self.assertEqual(labels.bind(folder / 'bt4.json', doc['shards'], info['labels_sha256'])[0], info)
            cloned = root / 'imported'
            self.assertEqual(cache.reuse_bt4(folder / 'bt4.json', info['labels_sha256'], cloned, manifest, original,
                                            lambda: None), info)
            self.assertTrue((cloned / 'bt4-59.npz').samefile(folder / 'bt4-59.npz'))
            cached = read(folder / 'bt4.json')
            cached['shards'][0]['sha256'] = 'wrong'
            with self.assertRaises(ValueError):
                cache.extended_teacher(cached, read(original), doc['shards'])

    def test_panel_grade_aligns_keys_and_rejects_wrong_weights(self):
        from benchmarks.evaluation import rev2_release_budget as grading

        with TemporaryDirectory() as temp:
            root = Path(temp)
            players = {}
            for key in ('candidate', 'release'):
                players[key] = root / key
                players[key].write_bytes(key.encode())
                save(root / f'book-{key}-cases.json', dict(weights_sha256=digest(players[key]), arm=key))
            cases = dict(candidate={'b': True, 'a': False}, release={'a': False, 'b': False})
            def validate(_, row):
                return {'puzzles': cases[row['arm']]}
            with (patch('benchmarks.reporting.rev2_replay.validate', side_effect=validate),
                  patch('benchmarks.reporting.rev2_gate.PANELS', {'puzzles': (2, .01)})):
                grade = grading.panels(root, root, players, lambda: None)['puzzles']
                self.assertEqual((grade['cases'], grade['candidate_successes'], grade['release_successes'],
                                  grade['change'], grade['within_margin']), (2, 1, 0, .5, True))
                players['release'].write_bytes(b'wrong')
                with self.assertRaises(ValueError):
                    grading.panels(root, root, players, lambda: None)

    def test_label_cost_uses_frozen_external_cache(self):
        from benchmarks.evaluation.rev2_release_budget import costs

        with TemporaryDirectory() as temp:
            root = Path(temp)
            source, teacher = root / 'archive.json', root / 'bt4.json'
            shard = dict(file='shard00.npz', rows=2, sha256='source')
            save(source, dict(shards=[dict(shard, seconds=123)]))
            save(teacher, dict(shards=[dict(seconds=8.5)]))
            recipe = dict(blend=.8, label_manifest=str(teacher))
            record = dict(shards=[shard], labels_sha256=digest(teacher), steps=1, positions=2,
                          train_s=.25, weights_sha256='weights', params=12, dev={}, curve=[dict(mean_batch_loss=[1.2, .5])])
            cost = costs(record, source, recipe)
            self.assertEqual((cost['label_cache_s'], cost['update_boards_per_s']), (8.5, 8))
            self.assertEqual(costs(record, source, dict(blend=0))['label_cache_s'], 0)
            with self.assertRaises(ValueError):
                costs(dict(record, labels_sha256='wrong'), source, recipe)

    def test_real_fit_entry_point_arguments_and_receipt_without_an_update(self):
        import mlx.core as mx
        mx.set_default_device(mx.cpu)
        recipe = dict(variant='registers', blend=.8, method='fade', auxiliary='regret', auxiliary_weight=.25,
                      label_manifest='/frozen/bt4.json', labels_sha256='labels')
        plan = budget.schedule('holyhell')
        init = dict(params=9885014, common='shared', full='init')
        orders = ['first', 'second']
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            work = Path(temp)
            source = work / 'source.json'
            source.write_text('{}')
            folder = work / 'contract-hash/holy-candidate'
            def fake_fit(src, dev, target, **kw):
                self.assertEqual((src, dev, target), (source, work / budget.DEV, folder))
                self.assertEqual({k: kw[k] for k in (*plan, *recipe)}, dict(**plan, **recipe))
                for name in ('model.safetensors', 'predictions.npz'):
                    (target / name).write_bytes(name.encode())
                row = dict(init='shared', steps=1954, params=9885014, curve=[dict(order=o) for o in orders],
                           train_s=2., dev={}, weights_sha256=digest(target / 'model.safetensors'),
                           predictions_sha256=digest(target / 'predictions.npz'))
                save(target / 'model.json', row)
                return row
            with patch('benchmarks.training.rev2.fit', side_effect=fake_fit):
                budget.fit_stage(work, folder, dict(teacher_sha256='bt4'), source, recipe, plan, orders,
                                 init, init, 'cpu', lambda: None)
            self.assertEqual(budget.verified_fit(folder, folder.parent.name, recipe, 'holyhell'), folder / 'model.safetensors')
            with self.assertRaises(ValueError):
                budget.verified_fit(folder, 'other-contract', recipe, 'holyhell')
            with self.assertRaises(ValueError):
                budget.verified_fit(folder, folder.parent.name, dict(recipe, variant='echo'), 'holyhell')
            (folder / 'model.safetensors').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                budget.verified_fit(folder, folder.parent.name, recipe, 'holyhell')


if __name__ == '__main__':
    unittest.main()
