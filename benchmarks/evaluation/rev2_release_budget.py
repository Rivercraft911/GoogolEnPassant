"""CPU reports for the 1M Holy Hell and 30M Book release-budget followups."""
from pathlib import Path

from benchmarks.data.rev2_bundle import DEVELOPMENT
from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_matches as matches
from benchmarks.reporting.rev2_comparison import compare, paired
from benchmarks.reporting.rev2_gate import ARCHIVE
from benchmarks.training.rev2_release_budget import verified_fit


def games(candidate, opponent, openings, stamp, count, folder):
    check(openings, stamp)
    if len(matches.book(openings)) != count:
        raise ValueError('Wrong number of opening pairs')
    matches.run(candidate, opponent, openings, folder)
    result = matches.aggregate([folder], openings, folder / 'paired', group_plies=4)
    run = result['by_run'][0]
    if (result['games'] != 2 * count or run['candidate']['weights_sha256'] != matches.digest(candidate)
            or run['opponent']['weights_sha256'] != matches.digest(opponent)):
        raise ValueError('Different match or incomplete set of pairings')
    fields = ('games', 'opening_families', 'wins', 'draws', 'losses', 'incomplete', 'score', 'observed_score_bounds',
              'paired_bootstrap_95pct', 'grouped', 'openings_sha256')
    return dict(candidate=run['candidate']['weights_sha256'], opponent=run['opponent']['weights_sha256'],
                **{k: result[k] for k in fields})


def costs(record, source, recipe):
    items = matches.read(source)['shards'][:len(record['shards'])]
    if [{k: s[k] for k in ('file', 'rows', 'sha256')} for s in items] != record['shards']:
        raise ValueError('Different training inputs in cost accounting')
    if recipe.get('label_manifest'):
        items = matches.read(check(Path(recipe['label_manifest']), record['labels_sha256']))['shards'][:len(items)]
    seconds = [s.get('seconds') for s in items] if recipe['blend'] else []
    return dict(positions=record['positions'], params=record['params'], steps=record['steps'],
                training_s=record['train_s'], update_boards_per_s=record['positions'] / record['train_s'],
                label_shard_seconds=seconds, label_cache_s=sum(seconds) if all(s is not None for s in seconds) else None,
                dev=record['dev'], mean_batch_loss_by_shard=[r['mean_batch_loss'] for r in record['curve']],
                weights=record['weights_sha256'])


def holy(work, root, spec, guard):
    from benchmarks.evaluation.family_eval import score_puzzles
    from benchmarks.evaluation.rev2_dev_checks import PUBLIC, SOURCES
    from benchmarks.training.rev2 import load_model
    from gep.evaluation import puzzles

    source = work / 'v61/data/manifest20.json'
    recipes = dict(candidate=spec['candidate'], archive=ARCHIVE)
    paths = {key: verified_fit(root / ('holy-' + key), root.name, recipe, 'holyhell')
             for key, recipe in recipes.items()}
    stats = compare([paths['candidate'].parent], [paths['archive'].parent])
    puzzle_path = check(work / PUBLIC, SOURCES[PUBLIC])
    rows = puzzles.read_puzzles(puzzle_path)
    profiles = {}
    for arm, path in paths.items():
        guard()
        check(source, matches.read(path.parent / 'request.json')['archive'])
        result = score_puzzles(load_model(path), rows)
        profiles[arm] = dict(puzzles=result, **costs(matches.read(path.with_suffix('.json')), source, recipes[arm]))
    guard()
    match = games(paths['candidate'], paths['archive'], work / 'v61/openings/dev.json', DEVELOPMENT, 128,
                  root / 'holy-development-games')
    return dict(comparison=stats, arms=profiles, development_games=match, public_puzzles=SOURCES[PUBLIC])


def panels(work, root, players, guard):
    from benchmarks.evaluation.rev2_guardrails import score
    from benchmarks.reporting.rev2_gate import PANELS
    from benchmarks.reporting.rev2_replay import validate

    arms = {}
    for name, weights in players.items():
        guard()
        path = root / f'book-{name}-cases.json'
        # Reuse a completed release reference if the shared grader already wrote it.
        reference = work / 'v61/guards/reference/book.json'
        if name == 'release' and reference.exists() and not path.exists():
            path = reference
        if not path.exists():
            score(work, weights, path)
        record = matches.read(path)
        if record['weights_sha256'] != matches.digest(weights):
            raise ValueError('Wrong guardrail weights')
        arms[name] = validate(work, record)
    result = {}
    for panel, (count, margin) in PANELS.items():
        a, b = (arms[arm][panel] for arm in ('candidate', 'release'))
        if a.keys() != b.keys() or len(a) != count:
            raise ValueError('Different panel members')
        keys = sorted(a)
        effect = paired([[a[k] for k in keys]], [[b[k] for k in keys]])
        result[panel] = dict(**effect, candidate_successes=sum(a.values()), release_successes=sum(b.values()),
                             margin=margin, within_margin=effect['change'] >= -margin,
                             lower_clears_margin=effect['ci95'][0] >= -margin)
    return result


def grade(work, root, spec, stage, guard):
    if stage == 'holy-grade':
        report = holy(work, root, spec, guard)
    else:
        w = verified_fit(root / 'book-candidate', root.name, spec['candidate'], 'book')
        request = matches.read(w.parent / 'request.json')
        source = check(root / 'source/manifest60.json', request['archive'])
        release = check(work.parent / 'releases/v1.0.0/book.safetensors', spec['releases']['book'])
        if stage == 'book-games':
            opponents = [('release', release, 'reserve', 512),
                         ('pawn', check(work / 'weights/pawn-1m.safetensors', matches.PAWN), 'transfer', 256),
                         ('l1', check(work / 'v23/kilroy/weights.safetensors', matches.L1), 'transfer', 256)]
            report = {}
            for name, other, split, count in opponents:
                guard()
                report[name] = games(w, other, work / f'v61/openings/{split}.json', spec['openings'][split],
                                     count, root / ('book-games-' + name))
        elif stage == 'book-panels':
            report = panels(work, root, dict(candidate=w, release=release), guard)
        else:
            raise ValueError('Unknown grading stage')
        report['training'] = costs(matches.read(w.with_suffix('.json')), source, request['recipe'])
        report['historical'] = matches.digest(root / f"book-history-{request['device']}.json")
    report['contract'] = matches.read(root / 'contract.json')['sha256']
    target = root / (stage + '.json')
    matches.save(target, report)
    print('Verified report', target, flush=True)
    return report
