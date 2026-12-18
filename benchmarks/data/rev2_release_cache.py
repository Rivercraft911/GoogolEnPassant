"""Extend the frozen 10M archive and optional BT4 targets to the first V27 30M."""
from time import monotonic

import numpy as np

from benchmarks.data import rev2_cache as cache, rev2_labels as labels
from benchmarks.evaluation.rev2_matches import L1, digest, l1_long, read, save


PREFIX = 20
TOTAL = 60
FIELDS = ('file', 'rows', 'sha256')


def entries(items):
    return [{key: row[key] for key in FIELDS} for row in items]


def check_manifest(doc, prefix, count=TOTAL):
    rows = doc['shards']
    if (doc['dev'] != prefix['dev'] or len(rows) != count
            or entries(rows[:PREFIX]) != entries(prefix['shards'])
            or any(r['rows'] != cache.BLOCK or r['file'] != f'shard{i:02}.npz'
                   for i, r in enumerate(rows))
            or len({r['sha256'] for r in rows}) != count):
        raise ValueError('Incorrect V27 training length, order, development panel or frozen prefix')
    return rows


def link_verified(src, dest, expected):
    cache.check(src, expected)
    if dest.exists():
        cache.check(dest, expected)
    else:
        dest.hardlink_to(src)


def extend(work, folder, frozen, *, l1_shards, check):
    """Audit the first 20 cached shards against their source and materialize only the next 40."""
    folder.mkdir(parents=True, exist_ok=True)
    base = read(frozen)
    check_manifest(base, base, PREFIX)
    # The caller holds an exclusive lock. A receipt is committed only after its shard.
    source_spec = dict(prefix=digest(frozen), screen=cache.PINS['v27/data/screen.json'],
                       long=cache.PINS['v27/data/long.json'], fields=list(cache.FIELDS),
                       protected=cache.PROTECTED, extension_teacher=L1 if l1_shards else None,
                       l1_shards=sorted(l1_shards))
    save(folder / 'source.json', source_spec)
    reserved = predict = None
    result = []
    for i in range(TOTAL):
        check()
        filename = f'shard{i:02}.npz'
        dest = folder / filename
        receipt = dest.with_suffix('.json')
        if receipt.exists():
            entry = read(receipt)
            cache.check(dest, entry['sha256'])
        else:
            start = monotonic()
            if reserved is None:
                reserved = cache.blocked(work)
            data = cache.source(work, i)
            if (len(data['x']) != cache.BLOCK or any(x.tobytes() in reserved for x in data['x'])):
                raise ValueError(f'Truncated or protected V27 source at {i}')
            if i < PREFIX:
                entry = base['shards'][i]
                link_verified(frozen.parent / filename, dest, entry['sha256'])
                with np.load(dest, allow_pickle=False) as old:
                    for k in cache.FIELDS:
                        np.testing.assert_array_equal(old[k], data[k], strict=True)
            else:
                label_s = 0.
                if i in l1_shards:
                    from benchmarks.data.teacher_cache import compiled_teacher, legal_targets
                    if predict is None:
                        weights = cache.check(work / 'v23/kilroy/weights.safetensors', L1)
                        predict = compiled_teacher(l1_long(weights, square_logits=True))
                    begin = monotonic()
                    data['teacher'] = legal_targets(predict, data, check=check)
                    label_s = monotonic() - begin
                tmp = dest.with_suffix('.pending.npz')
                np.savez(tmp, **data)
                tmp.replace(dest)
                entry = dict(file=filename, rows=cache.BLOCK, sha256=digest(dest),
                             teacher=L1 if i in l1_shards else None, seconds=label_s, preparation_s=monotonic() - start)
            save(receipt, entry)
            del data
        result.append(entry)
        print('Verified V27 shard', i, entry['sha256'], flush=True)
    doc = dict(shards=result, dev=base['dev'], source_sha256=digest(folder / 'source.json'))
    check_manifest(doc, base)
    save(folder / 'manifest60.json', doc)
    return doc


def extended_teacher(doc, original, shards):
    if (len(shards) != TOTAL or len(doc['shards']) != TOTAL or len(original['shards']) != PREFIX
            or doc['export'] != original['export']):
        raise ValueError('Expected the frozen export and exactly 20 + 40 BT4 shards')
    keys = ('file', 'rows', 'sha256', 'source_sha256', 'export')
    for row, old in zip(doc['shards'][:PREFIX], original['shards'], strict=True):
        if any(row[k] != old[k] for k in keys):
            raise ValueError('Different BT4 labels in frozen prefix')
    for i, (row, source) in enumerate(zip(doc['shards'], shards, strict=True)):
        if (row['rows'] != source['rows'] or row['source_sha256'] != source['sha256']
                or row['export'] != doc['export'] or row['file'] != f'bt4-{i:02}.npz'):
            raise ValueError('Different BT4 source, export, length or file order')


def reuse_bt4(path, stamp, folder, manifest, original, check):
    """Import a precomputed local cache with this exact extension, without scoring again."""
    doc, old, shards = read(labels.verify(path, stamp)), read(original), read(manifest)['shards']
    extended_teacher(doc, old, shards)
    labels.bind(path, shards, stamp)
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / 'source.json', dict(archive=digest(manifest), labels=digest(original), imported=stamp))
    for row in doc['shards']:
        check()
        link_verified(path.parent / row['file'], folder / row['file'], row['sha256'])
    return labels.publish(folder / 'bt4.json', doc['export'], doc['shards'], shards)


def bt4_cpu(work, manifest, original, batch, check):
    """Time a warm CPU batch and compare its legal distributions to the actual frozen cache."""
    from benchmarks.data.rev2_bt4 import EXPORTS, Teacher
    from benchmarks.data.rev2_calibration import sample

    first = read(manifest)['shards'][0]
    path = cache.check(manifest.parent / first['file'], first['sha256'])
    old = read(original)
    export = old['export']
    teacher = Teacher(work / f'v63/bt4/bt4-{EXPORTS[export]}.onnx')
    if teacher.sha != export:
        raise ValueError('Wrong local BT4 export')
    ids, data = sample(path)
    labels.generate(teacher, data, batch=batch, check=check)
    start = monotonic()
    probs, legal = labels.generate(teacher, data, batch=batch, check=check)
    elapsed = monotonic() - start
    with np.load(path, allow_pickle=False) as archive:
        counts = archive['count'].astype(np.int64)
    offsets = np.r_[0, counts.cumsum()]
    ref = np.zeros_like(probs)
    item = old['shards'][0]
    with np.load(labels.verify(original.parent / item['file'], item['sha256']), allow_pickle=False) as cached:
        flat = cached['probabilities']
        for n, j in enumerate(ids):
            ref[n, legal[n]] = flat[offsets[j]:offsets[j + 1]]
    timing = dict(rows=len(ids), batch=batch, seconds=elapsed, boards_per_s=len(ids) / elapsed,
                  additional_20m_hours=20_000_000 * elapsed / len(ids) / 3600)
    return teacher, labels.parity(probs, ref, legal), timing


def extend_bt4(work, folder, manifest, original, *, batch, check):
    """Reuse the original 20 exact label files. Check CPU export parity before extending."""
    source = read(manifest)['shards']
    old = read(original)
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / 'source.json', dict(archive=digest(manifest), labels=digest(original),
                                      export=old['export'], device='cpu', batch=batch))
    export = old['export']
    result = []
    teacher = None
    for i, s in enumerate(source):
        check()
        dest = folder / f'bt4-{i:02}.npz'
        receipt = dest.with_suffix('.json')
        if i < PREFIX:
            entry = old['shards'][i]
            link_verified(original.parent / entry['file'], dest, entry['sha256'])
        elif receipt.exists():
            entry = read(receipt)
            labels.verify(dest, entry['sha256'])
        else:
            if teacher is None:
                teacher, parity, _ = bt4_cpu(work, manifest, original, batch, check)
                save(folder / 'parity.json', parity)
            # A crash between publishing an owned shard and its receipt is recoverable.
            pending = folder / f'pending-{i:02}.npz'
            pending.unlink(missing_ok=True)
            entry = labels.label(teacher, manifest.parent / s['file'], s, pending, batch=batch, check=check)
            pending.replace(dest)
            entry['file'] = dest.name
            save(receipt, entry)
        result.append(entry)
        print('Verified BT4 shard', i, entry['sha256'], flush=True)
    extended_teacher(dict(export=export, shards=result), old, source)
    return labels.publish(folder / 'bt4.json', export, result, source)
