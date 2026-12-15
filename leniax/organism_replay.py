"""Extract source organisms and validate them by independent replay.

Extraction workers only use NumPy and SciPy. Import JAX and the simulator
at replay time so spawned workers never initialize an accelerator runtime.
"""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import numpy as np

from .evaluation import evaluation_cell
from .organisms import Tracker, find_regions

RADIUS = 13
BINS = 16


def extract(frames, rule, start, dense, schedule='track'):
    """Extract one source, sharing region snapshots between dense audit schedules.

    The standalone four-frame schedule has no track history. Its IDs identify
    individual observations, so repeated copies and prior mergers are unknown.
    """
    if schedule not in ('track', 'four', 'early'):
        raise ValueError('Expected track, four or early extraction')
    if dense and schedule != 'track':
        raise ValueError('Dense audits require the track schedule')
    base = dict(rule=rule, start=start)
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

    if schedule == 'four':
        steps = (64, 128, 256, 512)
        if len(frames) != len(steps):
            raise ValueError('Expected four frames at steps 64, 128, 256 and 512')
        observation = 0
        for step, frame in zip(steps, frames, strict=True):
            for region in find_regions(frame, RADIUS):
                propose('standard', step, region, observation, (), 1)
                observation += 1
        return list(candidates.values()), events, dict(**base, **counts)

    shape = frames.shape[-2:]
    trackers = {'standard': Tracker(shape, RADIUS)}
    if dense:
        trackers['dense'] = Tracker(shape, RADIUS)
    cadence = 8 if dense else 16
    if schedule == 'early':
        frames = frames[:256 // cadence]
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


def extract_rule(path, shape, index, rule, dense, schedule='track'):
    """Extract all starts for one rule from a float32 [time, rule, start, C, H, W] file."""
    frames = np.memmap(path, dtype=np.float32, mode='r', shape=shape)[:, index]
    return [extract(trajectory, rule, start, dense, schedule) for start, trajectory in enumerate(frames.swapaxes(0, 1))]


def measure(clip, final, time_constant=10):
    """Score a uint8 replay clip on the shared grid and, for final clips, the archive axes."""
    cell, multipart = evaluation_cell(clip, RADIUS)
    cell = '-'.join(map(str, cell))
    if not final:
        return dict(early_cell=cell)

    from .behavior import clip_signals

    signals = clip_signals(clip, 2, RADIUS, time_constant)
    return dict(cell=cell, multipart=bool(multipart), archive_bin=archive_bin(signals), **signals)


def archive_features(signals, bins=BINS):
    """Normalize both search axes once for the passive and evolutionary grids."""
    from .behavior import signal_bounds

    features = []
    for name in ('compactness', 'deformation'):
        low, high = signal_bounds(name, bins)
        value = signals[name]
        coord = 0. if value is None else (value - low) / (high - low)
        features.append(max(0., min(1., coord)))
    return features


def archive_bin(signals, bins=BINS):
    return '-'.join(str(min(bins - 1, int(x * bins))) for x in archive_features(signals, bins))


def validate(candidates, params, batch, *, family=None, keep_clips=False):
    """Replay 1,024 steps in isolation and continue localized survivors to 4,096."""
    if not candidates:
        return
    import jax
    from .discovery import localized, replay

    device = jax.default_device.value
    platform = device if isinstance(device, str) else device.platform if device is not None else jax.default_backend()
    buckets = defaultdict(list)
    for row in candidates:
        buckets[row['side']].append(row)
    with ThreadPoolExecutor(max_workers=4) as workers:
        for side, rows in sorted(buckets.items()):
            size = max(1, batch * 32 * 128**2 // side**2)
            stage = [(row, row['state']) for row in rows]
            for steps, horizon in ((1024, 1024), (3072, 4096)):
                survivors, measurements = [], []
                # Avoid simulating dozens of padded copies of the final survivor on CPU.
                if platform == 'cpu' and stage:
                    size = min(size, 1 << (len(stage) - 1).bit_length())
                for i in range(0, len(stage), size):
                    chunk = stage[i:i + size]
                    padded = chunk + [chunk[-1]] * (size - len(chunk))
                    x = np.stack([state for _, state in padded])
                    p = params[[row['rule'] for row, _ in padded]]
                    last, clips = jax.device_get(replay(x, p, steps, family=family))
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
                        sample = clip.copy()
                        if keep_clips and horizon == 4096:
                            row['clip'] = sample
                        time_constant = 10 if family is None else float(params[row['rule'], -1])
                        measurements.append((row, workers.submit(measure, sample, horizon == 4096, time_constant)))
                for row, task in measurements:
                    row.update(task.result())
                stage = survivors


def independent(row, schedule):
    """Keep unresolved mergers and multiple terminal groups out of individual coverage."""
    track = row['tracks'].get(schedule)
    return (track is not None and len(track['parents']) < 2 and row['status'] == 'confirmed'
            and row['terminal_groups'] == 1)
