"""Paired selection on previously unused rules, with warm end-to-end time budgets."""

import argparse
import csv
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from leniax.organism_search import Collection, Recipe, evaluate_batch

PANEL = Path('experiments/024_discovery_selection')
SEEDS = (601, 602, 603, 604, 605)
REFERENCE = Recipe((128, 128), 32, 'pilot')
LAYOUTS = (Recipe((128, 128), 32, 'full'), Recipe((256, 256), 8, 'full'), Recipe((512, 1024), 1, 'patches'))
GAINS = ('uniform', 'low', 'extremes')
BATCH = 64
REPLAY_BATCH = 4


def identifier(recipe):
    return f'{recipe.shape[1]}-{recipe.initializer}-{recipe.starts}-{recipe.schedule}-{recipe.extraction}'


def stored_recipe(data):
    """Restore the tuple of dimensions from a JSON trial."""
    fields = dict(data['recipe'])
    fields['shape'] = tuple(fields['shape'])
    return Recipe(**fields)


def panel():
    with (PANEL / 'rules.csv').open() as source:
        rows = list(csv.DictReader(source))
    keys = [(r['panel'], r['cohort'], int(r['index'])) for r in rows]
    if keys != [('select', group, i) for group in ('archived', 'fresh') for i in range(256)]:
        raise ValueError('Expected the archived and fresh halves of the selection panel')
    params = np.array([[r['m'], r['s']] for r in rows], np.float32)
    if not np.isfinite(params).all() or (params[:, 1] <= 0).any() or len(np.unique(params, axis=0)) != len(params):
        raise ValueError('Expected distinct finite rules with positive growth widths')
    return params


def order(seed):
    rng = np.random.default_rng(seed)
    return np.column_stack((rng.permutation(256), 256 + rng.permutation(256))).ravel()


def warm_replay():
    """Compile all isolation shapes, even the ones absent from the first source batch."""
    import jax
    from leniax.discovery import replay

    for side in (128, 256, 512):
        size = REPLAY_BATCH * 32 * 128**2 // side**2
        x = np.zeros((size, 1, side, side), np.float32)
        p = np.full((size, 2), .1, np.float32)
        for steps in (1024, 3072):
            jax.block_until_ready(replay(x, p, steps))


def stats(found, elapsed, count):
    rows = found.individuals
    visits = {(r['rule'], r['cell']) for r in rows}
    fresh = {(i, c) for i, c in visits if i >= 256}
    return dict(seconds=elapsed, evaluations=count, proposals=found.proposals, individuals=len(rows),
                groups=len(found.groups), archive_bins=len(found.archive), cells=len({c for i, c in visits}),
                rules=len({i for i, c in visits}), pairs=len(visits), fresh_cells=len({c for i, c in fresh}),
                fresh_rules=len({i for i, c in fresh}), moving=sum((r['coherent_speed'] or 0) > 0 for r in rows),
                zero_shift=sum(r['coherent_speed'] == 0 for r in rows), multipart=sum(r['multipart'] for r in rows))


def trial(recipe, seed, budget, params, pool, scratch):
    """Count only complete batches. Continue past the time cut to match source area."""
    found = Collection()
    checkpoints, visits = [], []
    elapsed = count = 0
    while count * recipe.sites < 512 * REFERENCE.sites or elapsed < budget:
        round_seed = seed + 1000 * (count // 512)
        ids = order(round_seed)[count % 512:count % 512 + BATCH]
        first = len(found.individuals)
        t0 = time.perf_counter()
        evaluate_batch(recipe, params, ids, round_seed, found, pool=pool, scratch=scratch, replay_batch=REPLAY_BATCH)
        elapsed += time.perf_counter() - t0
        count += BATCH
        checkpoints.append(stats(found, elapsed, count))
        visits.extend((count, r['rule'], r['cell'], r['archive_bin']) for r in found.individuals[first:])
    return dict(recipe=asdict(recipe), seed=seed, budget=budget, checkpoints=checkpoints, visits=visits)


def publish(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False) + '\n')
    tmp.replace(path)


def time_budget(root, shards):
    timings = []
    for shard in range(shards):
        data = json.loads((root / f'calibration-{shard}.json').read_text())
        last = data['checkpoints'][-1]
        if (last['evaluations'] != 512 or data['seed'] != 600 or data['shard'] != shard
                or stored_recipe(data) != REFERENCE or data['budget'] != 0.
                or not 0 < last['seconds'] < np.inf):
            raise ValueError('Incomplete pilot calibration')
        timings.append(last['seconds'])
    return float(np.mean(timings))


def trial_order(designs):
    # Rotate the order to distribute each contender across devices and time.
    return [(r, seed) for i, seed in enumerate(SEEDS) for r in designs[i % len(designs):] + designs[:i % len(designs)]]


def read_trial(root, recipe, seed):
    path = root / f'{identifier(recipe)}-{seed}.json'
    data = json.loads(path.read_text())
    if data['seed'] != seed or stored_recipe(data) != recipe:
        raise ValueError(f'Mismatched trial {path}')
    return data


def cutpoints(data):
    recipe = stored_recipe(data)
    timeline = data['checkpoints']
    target = REFERENCE.sites * 512
    area = next(r for r in timeline if r['evaluations'] * recipe.sites == target)
    timed = [r for r in timeline if r['seconds'] <= data['budget']]
    if timeline[-1]['seconds'] < data['budget']:
        raise ValueError('Trial ended before the time budget')
    return timed[-1] if timed else stats(Collection(), 0., 0), area


def rank(root, designs):
    """Prefer greater timed coverage, then fresh rules, then cheaper complete panels."""
    def key(recipe):
        cuts = [cutpoints(read_trial(root, recipe, s)) for s in SEEDS]
        return (-sum(t['cells'] for t, _ in cuts), -sum(t['fresh_rules'] for t, _ in cuts),
                sum(a['seconds'] for _, a in cuts))
    return sorted(designs, key=key)


def recipes(phase, root):
    gains = [replace(layout, schedule=g) for layout in LAYOUTS for g in GAINS]
    if phase == 'gains':
        return [REFERENCE, *gains]
    best_small = rank(root, gains[:3])[0]
    starts = [replace(best_small, starts=n) for n in (8, 16)]
    if phase == 'starts':
        return starts
    finalists = rank(root, gains + starts)[:2]
    return [replace(r, extraction=e) for r in finalists for e in ('early', 'four')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['calibrate', 'gains', 'starts', 'extraction'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scratch', type=Path)
    parser.add_argument('--workers', type=int, default=64)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.workers <= 0:
        parser.error('Check --shard, --shards and --workers')
    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    params = panel()
    if args.phase == 'calibrate':
        budget = 0.
        tasks = [(REFERENCE, 600, root / f'calibration-{args.shard}.json')]
    else:
        budget = time_budget(root, args.shards)
        designs = recipes(args.phase, root)
        tasks = [(r, s, root / f'{identifier(r)}-{s}.json') for r, s in trial_order(designs)[args.shard::args.shards]]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn')) as pool:
        warmed = set()
        for recipe, seed, path in tasks:
            if path.exists():
                saved = json.loads(path.read_text())
                if (saved['budget'] != budget or saved['shard'] != args.shard or saved['seed'] != seed
                        or stored_recipe(saved) != recipe):
                    raise ValueError(f'Mismatched trial at {path}. Use a new output directory.')
                cutpoints(saved)
                continue
            warm_seconds = 0.
            if recipe not in warmed:
                t0 = time.perf_counter()
                if not warmed:
                    warm_replay()
                evaluate_batch(recipe, params, order(599)[:BATCH], 599, Collection(), pool=pool,
                               scratch=args.scratch, replay_batch=REPLAY_BATCH)
                warm_seconds = time.perf_counter() - t0
                warmed.add(recipe)
            result = trial(recipe, seed, budget, params, pool, args.scratch)
            result.update(warm_seconds=warm_seconds, shard=args.shard)
            publish(path, result)
            print(path.stem, 'warmup', round(warm_seconds, 2), 'elapsed', round(result['checkpoints'][-1]['seconds'], 2),
                  'batches', len(result['checkpoints']), flush=True)


if __name__ == '__main__':
    main()
