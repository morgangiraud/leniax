"""Run the matched organism discovery screen. See experiments/023_organism_discovery."""

import argparse
import csv
import json
import multiprocessing as mp
import os
import tempfile
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from leniax.organisms import Tracker, find_regions

PANEL = Path('experiments/023_organism_discovery')
RADIUS = 13
BINS = 16


def read(path):
    with path.open(newline='') as source:
        return list(csv.DictReader(source))


def write(path, rows, columns):
    with path.open('w', newline='') as dest:
        writer = csv.DictWriter(dest, columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def extract(frames, rule, start, dense):
    """Track one source. Reuse identical region snapshots between audit schedules."""
    base = dict(rule=rule, start=start)
    shape = frames.shape[-2:]
    trackers = {'standard': Tracker(shape, RADIUS)}
    if dense:
        trackers['dense'] = Tracker(shape, RADIUS)
    candidates, events, rejected = {}, [], set()
    counts = Counter(oversize=0, faint=0, transient=0)

    def propose(schedule, step, region, track_id, parents, length):
        key = (step, id(region))
        if key in rejected:
            return
        if key not in candidates:
            crop = region.isolate()
            if crop is None:
                rejected.add(key)
                counts['oversize'] += 1
                return
            faint = bool(crop.max() <= .1)
            counts['faint'] += int(faint)
            candidates[key] = dict(**base, step=step, y=float(region.center[0]), x=float(region.center[1]),
                                   area=region.area, mass=region.mass, side=crop.shape[-1], faint=faint,
                                   tracks={}, state=crop)
        candidates[key]['tracks'][schedule] = dict(id=track_id, parents=parents, frames=length)

    cadence = 8 if dense else 16
    for step, frame in enumerate(frames, start=1):
        step *= cadence
        regions = find_regions(frame, RADIUS)
        if step <= 512 and step % 16 == 0:
            ids = trackers['standard'].update(step, regions)
            if dense and step in (64, 128, 256, 512):
                for track_id, region in zip(ids, regions):
                    propose('four', step, region, track_id, (), 1)
                    if step == 256:
                        propose('snapshot', step, region, track_id, (), 1)
        if dense:
            trackers['dense'].update(step, regions)

    for schedule, tracker in trackers.items():
        events.extend(dict(**base, schedule=schedule, **asdict(event)) for event in tracker.events)
        for p in tracker.proposals(min_frames=1):
            if p.frames < 2 and len(p.parents) < 2:
                counts['transient'] += 1
                continue
            propose(schedule, p.step, p.region, p.track_id, p.parents, p.frames)
    return list(candidates.values()), events, dict(**base, **counts)


def extract_rule(path, shape, index, rule, dense):
    frames = np.memmap(path, dtype=np.float32, mode='r', shape=shape)[:, index]
    return [extract(trajectory, rule, start, dense) for start, trajectory in enumerate(frames.swapaxes(0, 1))]


def audit_indices(seed, per_cohort):
    """Sample matched whole rules, so all starts and all recipes share audit membership."""
    rng = np.random.default_rng(seed + 2300)
    count = round(per_cohort * .1)
    return {int(offset + i) for offset in (0, 256) for i in rng.choice(per_cohort, count, replace=False)}


def source_batches(arm, params, per_cohort, batch, pool, scratch):
    """Stage bounded batches in shared memory while CPU workers track earlier worlds."""
    import jax
    from leniax import discovery, environments

    shape = (int(arm['height']), int(arm['width']))
    seed, starts = int(arm['seed']), int(arm['starts'])
    spacing = None if arm['spacing_R'] == 'native' else int(arm['spacing_R'])
    audit = audit_indices(seed, per_cohort)
    indices = [i + offset for i in range(per_cohort) for offset in (0, 256)]
    pending = deque()

    def submit(path, frames, subset, dense):
        shared = np.memmap(path, dtype=np.float32, mode='w+', shape=frames.shape)
        shared[:] = frames
        del shared
        return [pool.submit(extract_rule, path, frames.shape, j, r, dense) for j, r in enumerate(subset)]

    def collect():
        path, batch_tasks, stats = pending.popleft()
        tasks = batch_tasks.result()
        results = [task.result() for task in tasks]
        path.unlink()
        return results, stats

    with ThreadPoolExecutor(max_workers=2) as transfers:
        for dense in (True, False):
            order = [r for r in indices if (r in audit) == dense]
            size = max(1, batch // 4) if dense else batch
            for i in range(0, len(order), size):
                if len(pending) >= 8:
                    yield collect()
                subset = order[i:i + size]
                ids = np.pad(subset, (0, size - len(subset)), mode='edge')
                worlds = environments.generate(params[ids], ids, seed, shape, starts, arm['initializer'], spacing)
                stats, frames = discovery.observe(worlds, params[ids], 1024 if dense else 512, 8 if dense else 16)
                stats = jax.device_get(stats)
                path = scratch / f'{dense}-{i}.bin'
                frames.copy_to_host_async()
                tasks = transfers.submit(submit, path, frames, subset, dense)
                pending.append((path, tasks, stats))
        while pending:
            yield collect()


def measure(clip, final):
    from tools.score_signals import evaluation_cell

    cell, multipart = evaluation_cell(clip, RADIUS)
    cell = '-'.join(map(str, cell))
    if not final:
        return dict(early_cell=cell)

    from leniax.behavior import clip_signals

    signals = clip_signals(clip, 2, RADIUS, 10)
    return dict(cell=cell, multipart=bool(multipart), archive_bin=archive_bin(signals), **signals)


def archive_bin(signals, bins=BINS):
    from leniax.behavior import signal_bounds

    coords = []
    for name in ('compactness', 'deformation'):
        low, high = signal_bounds(name, bins)
        value = signals[name]
        coord = 0 if value is None else int(bins * (value - low) / (high - low))
        coords.append(max(0, min(bins - 1, coord)))
    return '-'.join(map(str, coords))


def validate(candidates, params, batch):
    """Replay 1,024 steps in isolation and continue localized survivors to 4,096."""
    import jax
    from leniax.discovery import localized, replay

    buckets = defaultdict(list)
    for row in candidates:
        buckets[row['side']].append(row)
    with ThreadPoolExecutor(max_workers=4) as workers:
        for side, rows in sorted(buckets.items()):
            size = max(1, batch * 32 * 128**2 // side**2)
            stage = [(row, row['state']) for row in rows]
            for steps, horizon in ((1024, 1024), (3072, 4096)):
                survivors, measurements = [], []
                for i in range(0, len(stage), size):
                    chunk = stage[i:i + size]
                    padded = chunk + [chunk[-1]] * (size - len(chunk))
                    x = np.stack([state for _, state in padded])
                    p = params[[row['rule'] for row, _ in padded]]
                    last, clips = jax.device_get(replay(x, p, steps))
                    for (row, _), state, clip in zip(chunk, last, clips):
                        row['horizon'] = horizon
                        if not localized(state):
                            row['status'] = 'extinct' if state.max() <= 1e-7 else 'nonlocal'
                            continue
                        row['status'] = 'confirmed'
                        if horizon == 1024:
                            survivors.append((row, state.copy()))
                        else:
                            row['terminal_groups'] = len(find_regions(state, RADIUS))
                        measurements.append((row, workers.submit(measure, clip.copy(), horizon == 4096)))
                for row, task in measurements:
                    row.update(task.result())
                stage = survivors


def independent(row, schedule):
    """Keep unresolved mergers and multiple terminal groups out of individual coverage."""
    track = row['tracks'].get(schedule)
    return (track is not None and len(track['parents']) < 2 and row['status'] == 'confirmed'
            and row['terminal_groups'] == 1)


def link_snapshots(rows, events):
    """Apply the same contact exclusions to snapshot and tracked proposals on the audit panel."""
    merged = {(e['rule'], e['start'], e['children'][0]): e['parents']
              for e in events if e['schedule'] == 'standard' and e['kind'] == 'merge'}
    for row in rows:
        for name in ('four', 'snapshot'):
            track = row['tracks'].get(name)
            if track is not None:
                track['parents'] = merged.get((row['rule'], row['start'], track['id']), ())


def same_step_counts(individuals):
    """Lower bounds from representatives sampled simultaneously in one source."""
    frames = defaultdict(set)
    for row in individuals:
        frames[row['rule'], row['start'], row['step']].add(row['cell'])
    different, nonadjacent = set(), set()
    for (rule, start, _), cells in frames.items():
        if len(cells) < 2:
            continue
        different.add((rule, start))
        coords = np.array([c.split('-') for c in cells], dtype=int)
        if np.any(np.ptp(coords, axis=0) >= 2):
            nonadjacent.add((rule, start))
    return dict(same_step_worlds=len(different), nonadjacent_worlds=len(nonadjacent))


def summarize(rows, audit):
    standard = [r for r in rows if 'standard' in r['tracks']]
    confirmed = [r for r in standard if independent(r, 'standard')]
    worlds = defaultdict(set)
    archive = {}
    for row in confirmed:
        worlds[row['rule'], row['start']].add(row['cell'])
        archive.setdefault(row['archive_bin'], row['id'])
    consistent = [r for r in confirmed if r['early_cell'] == r['cell']]
    retained = set(archive.values())
    metrics = dict(proposals=len(standard), confirmed=len(confirmed), groups=sum(r['status'] == 'confirmed' for r in standard) - len(confirmed),
                   successful_rules=len({r['rule'] for r in confirmed}), cells=len({r['cell'] for r in confirmed}),
                   rule_cells=len({(r['rule'], r['cell']) for r in confirmed}), archive_bins=len(archive),
                   archive_cells=len({r['cell'] for r in confirmed if r['id'] in retained}),
                   archive_bins_64=len({archive_bin(r, 64) for r in confirmed}),
                   large=sum(r['side'] > 128 for r in confirmed), faint_confirmed=sum(r['faint'] for r in confirmed),
                   changed=len(confirmed) - len(consistent), same_cell_coverage=len({r['cell'] for r in consistent}),
                   multi_worlds=sum(n > 1 for n in Counter((r['rule'], r['start']) for r in confirmed).values()),
                   stationary=sum(r['coherent_speed'] == 0 for r in confirmed),
                   moving=sum((r['coherent_speed'] or 0) > 0 for r in confirmed),
                   multipart=sum(r['multipart'] for r in confirmed), multi_cell_worlds=sum(len(s) > 1 for s in worlds.values()))
    metrics.update(same_step_counts(confirmed))
    for cohort, offset in (('archived', 0), ('fresh', 256)):
        subset = [r for r in confirmed if offset <= r['rule'] < offset + 256]
        metrics[f'{cohort}_cells'] = len({r['cell'] for r in subset})
        metrics[f'{cohort}_successful_rules'] = len({r['rule'] for r in subset})
    pairs = {
        name: {(r['rule'], r['cell']) for r in rows if r['rule'] in audit and independent(r, name)}
        for name in ('standard', 'dense', 'four', 'snapshot')
    }
    audited = {name: {cell for _, cell in visits} for name, visits in pairs.items()}
    metrics.update(audited_rules=len(audit), audit_cells=len(audited['standard']), dense_cells=len(audited['dense']),
                   audit_pairs=len(pairs['standard']), dense_pairs=len(pairs['dense']),
                   extra_pairs=len(pairs['dense'] - pairs['standard']), missed_pairs=len(pairs['standard'] - pairs['dense']),
                   audit_extra=len(audited['dense'] - audited['standard']), snapshot_cells=len(audited['snapshot']),
                   four_cells=len(audited['four']))
    return metrics, archive


def initial_metrics(worlds):
    fields = ('intensity', 'occupied', 'growth', 'growth_std', 'growing')
    return {f'initial_{key}': float(np.mean([float(r[key]) for r in worlds])) for key in fields}


def save(directory, candidates, events, worlds, archive):
    states = {}
    failures = Counter()
    for row in candidates:
        state = row.pop('state')
        if row['status'] == 'confirmed' or failures[row['status']] < 8:
            states[str(row['id'])] = state
            failures[row['status']] += 1
        row['individual'] = independent(row, 'standard')
        row['tracks'] = json.dumps(row['tracks'], separators=(',', ':'))
    np.savez_compressed(directory / 'states.npz', **states)
    write(directory / 'worlds.csv', worlds, list(worlds[0]))
    write(directory / 'events.csv', events, ['rule', 'start', 'schedule', 'step', 'kind', 'parents', 'children'])
    columns = ('id rule start step y x area mass side faint tracks horizon status early_cell terminal_groups cell multipart '
               'archive_bin compactness anisotropy coherent_speed deformation motion_confidence individual').split()
    write(directory / 'candidates.csv', candidates, columns)
    write(directory / 'archive.csv', [dict(archive_bin=k, id=v) for k, v in archive.items()], ['archive_bin', 'id'])


def run(arm, params, args, pool, directory):
    from leniax.environments import lattice

    t0 = time.monotonic()
    worlds, events, rows = [], [], []
    with tempfile.TemporaryDirectory(dir=args.scratch) as scratch:
        for results, stats in source_batches(arm, params, args.per_cohort, args.batch, pool, Path(scratch)):
            for j, starts in enumerate(results):
                for k, (candidates, contacts, info) in enumerate(starts):
                    rows.extend(candidates)
                    events.extend(contacts)
                    worlds.append(dict(**info, **{name: float(values[j, k]) for name, values in stats.items()}))
    source_seconds = time.monotonic() - t0
    print(arm['id'], len(worlds), 'worlds,', len(rows), 'crops in', round(source_seconds, 2), 's', flush=True)
    for index, row in enumerate(rows):
        row['id'] = index
    validate(rows, params, args.batch)
    link_snapshots(rows, events)
    metrics, archive = summarize(rows, audit_indices(int(arm['seed']), args.per_cohort))
    save(directory, rows, events, worlds, archive)
    shape = (int(arm['height']), int(arm['width']))
    spacing = None if arm['spacing_R'] == 'native' else int(arm['spacing_R'])
    ny, nx = lattice(shape, arm['initializer'], spacing)
    result = dict(**arm, rules=2 * args.per_cohort, **metrics, **initial_metrics(worlds), spacing_y=shape[0] / ny, spacing_x=shape[1] / nx,
                  source_seconds=source_seconds, seconds=time.monotonic() - t0)
    (directory / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(arm['id'], metrics['confirmed'], 'individuals,', metrics['cells'], 'cells in', round(result['seconds'], 2), 's', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trial', action='append', help='Exact screen.csv ID, repeat to run multiple trials')
    parser.add_argument('--per-cohort', type=int, default=256, help='Reduce for smoke tests only')
    parser.add_argument('--batch', type=int, default=4, help='Rules per source batch')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--scratch', type=Path, help='Temporary snapshot storage, preferably tmpfs')
    parser.add_argument('--shard', type=int, default=0, help='Zero-based index within --shards')
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    if min(args.batch, args.workers) < 1 or not 1 <= args.per_cohort <= 256 or not 0 <= args.shard < args.shards:
        parser.error('Invalid batch, workers, cohort size or shard')
    trials = read(PANEL / 'screen.csv')
    if args.trial:
        trials = [r for r in trials if r['id'] in args.trial]
        if len(trials) != len(set(args.trial)):
            parser.error('Unknown trial ID')
    rules = read(PANEL / 'rules.csv')
    if [(r['cohort'], int(r['index'])) for r in rules] != [(c, i) for c in ('archived', 'fresh') for i in range(256)]:
        parser.error('Expected 256 ordered archived rules followed by 256 fresh rules')
    params = np.array([[r['m'], r['s']] for r in rules], np.float32)
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn')) as pool:
        for arm in trials[args.shard::args.shards]:
            if (arm['amplitude'], arm['source_steps'], arm['isolation_steps'], arm['confirmation_steps']) != ('balanced8', '512', '1024', '4096'):
                parser.error('The screen requires balanced8 with horizons 512, 1024 and 4096')
            dest = args.output / arm['id']
            if dest.exists():
                result = json.loads((dest / 'summary.json').read_text())
                if result['rules'] != 2 * args.per_cohort or any(result[key] != value for key, value in arm.items()):
                    raise ValueError(f'Incompatible result at {dest}. Choose a new output directory.')
                continue
            with tempfile.TemporaryDirectory(dir=args.output) as tmp:
                run(arm, params, args, pool, Path(tmp))
                os.rename(tmp, dest)


if __name__ == '__main__':
    main()
