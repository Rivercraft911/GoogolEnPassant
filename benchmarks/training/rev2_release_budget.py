"""Local release-budget followups to a frozen Rev 2 nominee. Preview is read-only."""
import argparse
from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

from benchmarks.data import rev2_release_cache as cache
from benchmarks.data.rev2_cache import BLOCK, PINS, PROTECTED, check
from benchmarks.data.rev2_calibration import BOOK
from benchmarks.reporting.rev2_gate import ARCHIVE, contract_data
from benchmarks.evaluation.rev2_matches import digest, read, save


HISTORICAL = {
    'fit.py': '3b7bc53911a2f975d64da9e6a3d2b96d3a611a7dbe803d4511a7056e470cf5c4',
    'larger/variants.py': '223794404ec5f6de9ef42aa97e1f6a20de26904560745d4708e5edc2de18c592',
    'data/long_input.py': '77b36d48d94e30568d7beaa400076774340941c6eb7c4ef1eb6a8786d5b75209',
    'family.py': '5859d1f15bc5bf5dccdcc2fd87cd7807d22d70bd3e98df2b4b89d55fe6808fc7',
}
CONFIG = 'ee7708a0334bd6ac908492cd01462c64e37b92a7f44ce80b97cf15b939a07b89'
ORDERS = 'v61/summaries/order-echo.json'
STAGES = ('holy-fit', 'holy-grade', 'book-check', 'book-source', 'book-label-rate', 'book-labels',
          'book-fit', 'book-games', 'book-panels')
DEV = 'v59/panel/dev.npz'
ORDER_SHA = '0298ce79f53ecfb25d7297294425bdb53b0e8905800e830dadd9ae1996f02ac3'


def schedule(size):
    blocks, seed, order = dict(holyhell=(2, 6231, 6231), book=(60, 2701, 27000))[size]
    return dict(size=size, seed=seed, order_seed=order, positions=BLOCK * blocks, batch=512, warmup=256)


def steps(plan):
    return plan['positions'] // BLOCK * ((BLOCK + plan['batch'] - 1) // plan['batch'])


def plan_for(stage, recipe):
    size = 'holyhell' if stage.startswith('holy') else 'book'
    schedule_ = schedule(size)
    return dict(stage=stage, schedule=schedule_, steps=steps(schedule_),
                arms=['archive', 'candidate'] if size == 'holyhell' else ['candidate'],
                recipe=recipe, extra_bt4_rows=20_000_000 if recipe.get('label_manifest') and size == 'book' else 0)


def order_hashes(plan):
    result = []
    for i in range(plan['positions'] // BLOCK):
        order = np.random.default_rng([plan['order_seed'], i]).permutation(BLOCK).astype(np.int32)
        result.append(hashlib.sha256(order.tobytes()).hexdigest())
    return result


def l1_extension(recipe):
    if recipe.get('label_manifest') or not recipe['blend']:
        return []
    from benchmarks.training.rev2 import teacher_share
    return [i for i in range(cache.PREFIX, cache.TOTAL)
            if teacher_share(recipe['blend'], recipe['method'], i * BLOCK, BLOCK, cache.TOTAL * BLOCK) > 0]


def historical(work, spec, orders):
    old = work / 'v27'
    for name, stamp in HISTORICAL.items():
        check(old / name, stamp)
    run = old / 'runs/book_echo-2701'
    config = read(check(run / 'config.json', CONFIG))
    if (config['screen'] != PINS['v27/data/screen.json'] or config['long'] != PINS['v27/data/long.json']
            or spec['releases']['book'] != BOOK):
        raise ValueError('Different historical Book training or release')
    # Read the actual per-boundary metadata and validate the reconstructed shuffle
    # against a separately recorded V61 reconstruction. V27 did not log order hashes.
    for i in range(60):
        seen = (i + 1) * BLOCK
        record = read(run / f'model-{seen}.json')
        wanted = dict(model='book_echo', inference='book_echo', params=982214, seed=2701,
                      seen=seen, step=(i + 1) * 977, horizon=122 if i < 10 else 60)
        if any(record[k] != v for k, v in wanted.items()):
            raise ValueError(f'Unexpected V27 training boundary at {seen}')
    if record['weights_sha256'] != BOOK:
        raise ValueError('Final V27 checkpoint differs from the release')
    check(run / record['weights'], BOOK)
    check(work.parent / 'releases/v1.0.0/book.safetensors', BOOK)
    recorded = read(check(work / ORDERS, ORDER_SHA))
    if (recorded['orders'] != orders or recorded['training'] != HISTORICAL['fit.py']
            or recorded['config'] != CONFIG or recorded['weights'] != BOOK):
        raise ValueError('Reconstructed shuffles disagree with V61 or its provenance')
    source = importlib.util.spec_from_file_location('_budget_v27_variants', old / 'larger/variants.py')
    variants = importlib.util.module_from_spec(source)
    source.loader.exec_module(variants)
    return (lambda: variants.make_large('echo', 'book')), dict(
        config=CONFIG, code=HISTORICAL, v61_orders=digest(work / ORDERS), weights=BOOK,
        original_mlx=config['mlx'], original_train_s=record['total_seconds'])


def initial(factory, seed):
    import mlx.core as mx
    from benchmarks.training.rev2 import fingerprint
    from benchmarks.training.rev2_regret import inference
    from gep.models.backbone import count_params
    mx.random.seed(seed)
    model = factory()
    weights = inference(model.parameters())
    head_size = count_params(model.training_regret) if hasattr(model, 'training_regret') else 0
    return dict(common=fingerprint(weights, common=True), full=fingerprint(weights),
                params=count_params(model) - head_size)


def fit_initial(recipe, plan, reference):
    from benchmarks.models.rev2 import build
    from benchmarks.training.rev2_regret import attach

    size, variant = plan['size'], recipe['variant']
    factory = attach if recipe.get('auxiliary', 'none') != 'none' else build
    start = initial(lambda: factory(size, variant), plan['seed'])
    limit = 10_000_000 if size == 'holyhell' else 999_999
    if start['params'] > limit or start['common'] != reference['common']:
        raise ValueError(f'{size} {variant} exceeds the budget or has different common initialization')
    return start


def fit_stage(work, folder, spec, source, recipe, plan, orders, reference, start, device, guard):
    from benchmarks.training.rev2 import fit

    folder.mkdir(parents=True, exist_ok=True)
    request = dict(contract=folder.parent.name, schedule=plan, recipe=recipe, initial=start, reference=reference, orders=orders,
                   device=device, archive=digest(source), teacher=spec['teacher_sha256'] if recipe['blend'] else None)
    save(folder / 'request.json', request)
    record = fit(source, work / DEV, folder, **plan, **recipe, check=guard)
    if (record['params'] != start['params'] or record['init'] != start['common']
            or record['steps'] != steps(plan) or [r['order'] for r in record['curve']] != orders):
        raise ValueError('Training diverged from the verified initialization, order or budget')
    receipt = dict(request=digest(folder / 'request.json'), model=digest(folder / 'model.json'),
                   weights=record['weights_sha256'], predictions=record['predictions_sha256'])
    save(folder / 'receipt.json', receipt)
    print(folder, record['params'], 'parameters', record['train_s'], 'update seconds', record['dev'], flush=True)


def verified_fit(folder, contract, recipe, size):
    """Bind grading to the frozen arm and complete run even if a directory was moved."""
    receipt = read(folder / 'receipt.json')
    for name, key in [('request.json', 'request'), ('model.json', 'model'),
                      ('model.safetensors', 'weights'), ('predictions.npz', 'predictions')]:
        check(folder / name, receipt[key])
    request = read(folder / 'request.json')
    plan = schedule(size)
    expected = recipe.copy()
    if size == 'book' and expected.get('label_manifest'):
        extended = read(folder.parent / 'extended-labels.json')
        if extended['original'] != expected['labels_sha256']:
            raise ValueError('Different frozen BT4 prefix')
        expected.update(label_manifest=str(folder.parent / 'labels/bt4.json'), labels_sha256=extended['labels_sha256'])
    if request['contract'] != contract or request['recipe'] != expected or request['schedule'] != plan:
        raise ValueError('Checkpoint belongs to a different release-budget trial')
    return folder / 'model.safetensors'


@contextmanager
def stage_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def execute(args, work, root, spec, guard):
    import mlx.core as mx
    device = args.device
    mx.set_default_device(mx.gpu if device == 'metal' else mx.cpu)
    mx.set_cache_limit(550 * 2**20)
    # Model and trainer modules are imported after selecting the local device.
    from benchmarks.reporting.rev2_gate import MANIFEST, locked_teacher
    from benchmarks.training.rev2_confirm import trainer_lock

    stage = args.stage
    use_metal = device == 'metal'
    if use_metal and stage not in ('holy-fit', 'book-check', 'book-fit', 'book-source'):
        raise ValueError('Teacher extension and all evaluations use CPU')
    if stage in ('book-label-rate', 'book-labels') and not spec['candidate'].get('label_manifest'):
        raise ValueError('This nominee does not use BT4')
    frozen = check(work / 'v61/data/manifest20.json', MANIFEST)
    base = read(frozen)
    if spec['manifest_sha256'] != MANIFEST or base['dev'] != PROTECTED[DEV]:
        raise ValueError('Different frozen archive or development panel')
    cache.check_manifest(base, base, cache.PREFIX)
    recipe = spec['candidate'].copy()
    guard()
    with stage_lock(root), (trainer_lock(work) if use_metal else nullcontext()):
        save(root / 'contract.json', dict(sha256=args.contract_sha256, candidate=recipe))
        if stage in ('holy-grade', 'book-games', 'book-panels'):
            from benchmarks.evaluation.rev2_release_budget import grade
            return grade(work, root, spec, stage, guard)
        locked_teacher(spec, cache.entries(base['shards']))
        books = root / 'source'
        manifest = books / 'manifest60.json'
        label_file = root / 'labels/bt4.json'
        if stage == 'book-label-rate':
            _, parity, timing = cache.bt4_cpu(work, frozen, Path(recipe['label_manifest']), args.label_batch, guard)
            print(json.dumps(dict(parity=parity, timing=timing), indent=2), flush=True)
            return
        if stage == 'book-source':
            cache.extend(work, books, frozen, l1_shards=l1_extension(recipe), check=guard)
            save(root / 'archive.json', dict(sha256=digest(manifest)))
            return
        if stage in ('book-fit', 'book-labels'):
            check(manifest, read(root / 'archive.json')['sha256'])
            shards = cache.check_manifest(read(manifest), base)
            if recipe.get('label_manifest'):
                original = Path(recipe['label_manifest'])
                if stage == 'book-labels':
                    if args.existing_labels:
                        info = cache.reuse_bt4(args.existing_labels, args.existing_labels_sha256, root / 'labels',
                                               manifest, original, guard)
                    else:
                        info = cache.extend_bt4(work, root / 'labels', manifest, original,
                                                batch=args.label_batch, check=guard)
                    save(root / 'extended-labels.json', dict(original=recipe['labels_sha256'], **info))
                    return
                info = read(root / 'extended-labels.json')
                if info['original'] != recipe['labels_sha256'] or info['teacher_export'] != spec['teacher_sha256']:
                    raise ValueError('BT4 extension belongs to another freeze')
                check(label_file, info['labels_sha256'])
                cache.extended_teacher(read(label_file), read(original), shards)
                recipe.update(label_manifest=str(label_file), labels_sha256=info['labels_sha256'])
        size = 'holyhell' if stage == 'holy-fit' else 'book'
        plan = schedule(size)
        orders = order_hashes(plan)
        if size == 'book':
            factory, history = historical(work, spec, orders)
            if mx.__version__ != history['original_mlx']:
                raise ValueError('Use the historical MLX version for the Book comparison')
            reference = initial(factory, plan['seed'])
            if device == 'cpu' and reference['common'] != read(work / ORDERS)['initial']:
                raise ValueError('Different historical CPU initialization')
            start = fit_initial(recipe, plan, reference)
            result = dict(**history, device=device, original=reference, candidate=start, orders=orders)
            save(root / f'book-history-{device}.json', result)
            if stage == 'book-check':
                print('Verified historical Book order and initialization', json.dumps(result, indent=2))
                return
            fit_stage(work, root / 'book-candidate', spec, manifest, recipe, plan, orders, reference, start, device, guard)
        else:
            from benchmarks.models.rev2 import build
            reference = initial(lambda: build(size, 'echo'), plan['seed'])
            candidate = fit_initial(recipe, plan, reference)
            for name, arm, start in [('archive', ARCHIVE, reference), ('candidate', recipe, candidate)]:
                guard()
                fit_stage(work, root / ('holy-' + name), spec, frozen, arm, plan, orders, reference, start, device, guard)
                mx.clear_cache()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=STAGES)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--contract-sha256', required=True)
    p.add_argument('--execute', action='store_true', help='Run this one stage. The default prints its plan.')
    p.add_argument('--device', choices=('cpu', 'metal'), default='cpu')
    p.add_argument('--label-batch', type=int, default=64)
    p.add_argument('--existing-labels', type=Path, help='Reuse an existing local 30M BT4 manifest')
    p.add_argument('--existing-labels-sha256')
    args = p.parse_args(argv)
    if (bool(args.existing_labels) != bool(args.existing_labels_sha256)
            or args.existing_labels and args.stage != 'book-labels'):
        p.error('Supply both existing-labels arguments, only for book-labels')
    if args.label_batch < 1:
        p.error('--label-batch must be positive')
    work = args.work.resolve()
    spec = contract_data(args.contract, args.contract_sha256)
    root = work / 'v63/release-budget' / args.contract_sha256
    print(json.dumps(dict(**plan_for(args.stage, spec['candidate']), output=str(root)), indent=2), flush=True)
    def guard():
        if any(stop.exists() for stop in (work / 'v63/control/STOP', root / 'STOP', work / 'v61/control/STOP')):
            raise SystemExit('Stop requested')
    if args.execute:
        guard()
        execute(args, work, root, spec, guard)


if __name__ == '__main__':
    main()
