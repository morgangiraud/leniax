"""Discover independently viable organisms in a batch of single-channel v1 rules."""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import ArrayLike

from .organism_replay import extract, extract_rule, independent, validate


@dataclass(frozen=True)
class Recipe:
    """Experimental settings. Dimensions use (height, width)."""

    shape: tuple[int, int]
    starts: int
    initializer: str
    schedule: str = 'uniform'
    extraction: str = 'track'

    @property
    def sites(self) -> int:
        return self.shape[0] * self.shape[1] * self.starts


# Selected by the paired time and area comparison in experiment 024.
DISCOVERY = Recipe((128, 128), 32, 'full', 'low', 'early')


@dataclass
class Collection:
    """All accepted isolates, first winner per behavior bin and source lineage events."""

    individuals: list[dict] = field(default_factory=list)
    archive: dict[str, dict] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    groups: list[dict] = field(default_factory=list)
    proposals: int = 0
    oversize: int = 0


def _observe(recipe, params, indices, seed):
    from . import discovery, environments

    spacing = None if recipe.initializer == 'pilot' else 2
    worlds = environments.generate(params[indices], indices, seed, recipe.shape, recipe.starts,
                                   recipe.initializer, spacing, schedule=recipe.schedule)
    if recipe.extraction == 'four':
        # Transfer four frames only. No host-side trajectory is needed for this control.
        _, frames = discovery.observe(worlds, params[indices], 512, 64)
        return frames[np.array([0, 1, 3, 7])]
    if recipe.extraction not in ('early', 'track'):
        raise ValueError('Expected early, track or four')
    return discovery.observe(worlds, params[indices], 256 if recipe.extraction == 'early' else 512, 16)[1]


def _extract(frames, indices, schedule, pool, scratch):
    if pool is None:
        frames = np.asarray(frames)
        for i, rule in enumerate(indices):
            for j in range(frames.shape[2]):
                yield extract(frames[:, i, j], int(rule), j, False, schedule)
        return

    with TemporaryDirectory(dir=scratch) as directory:
        path = Path(directory) / 'frames.bin'
        shared = np.memmap(path, dtype=np.float32, mode='w+', shape=frames.shape)
        shared[:] = frames
        del shared
        jobs = [pool.submit(extract_rule, path, frames.shape, i, int(rule), False, schedule)
                for i, rule in enumerate(indices)]
        for job in jobs:
            yield from job.result()


def evaluate_batch(
    recipe: Recipe,
    params: np.ndarray,
    indices: np.ndarray,
    seed: int,
    collection: Collection,
    *,
    pool: ProcessPoolExecutor | None = None,
    scratch: Path | None = None,
    replay_batch: int = 4,
) -> None:
    """Insert every confirmed individual from selected rule IDs into a shared collection.

    A seed and rule ID identify the source texture. Keep both stable when comparing
    gain schedules. With a worker pool, scratch holds one batch of float32 frames.
    """
    params = np.asarray(params, dtype=np.float32)
    indices = np.asarray(indices)
    if params.ndim != 2 or params.shape[1] != 2:
        raise ValueError('Expected an array of (m, s) pairs')
    if (indices.ndim != 1 or not indices.size or indices.dtype.kind not in 'iu'
            or np.any(indices < 0) or np.any(indices >= len(params))):
        raise ValueError('Expected one or more valid integer rule indices')
    if replay_batch < 1:
        raise ValueError('Replay batch size must be positive')
    frames = _observe(recipe, params, indices, seed)
    candidates = []
    for proposals, events, info in _extract(frames, indices, recipe.extraction, pool, scratch):
        candidates.extend(proposals)
        collection.events.extend(dict(seed=seed, **event) for event in events)
        collection.oversize += info['oversize']
    collection.proposals += len(candidates)
    validate(candidates, params, replay_batch)
    for row in candidates:
        if row['status'] != 'confirmed':
            continue
        row['seed'] = seed
        row['m'], row['s'] = map(float, params[row['rule']])
        if independent(row, 'standard'):
            collection.individuals.append(row)
            collection.archive.setdefault(row['archive_bin'], row)
        else:
            collection.groups.append(row)


def _save(path: Path, params: np.ndarray, seed: int, found: Collection) -> None:
    """Keep metadata readable and all accepted crops replayable without pickle."""
    states = {}
    records: dict[str, list[dict]] = {}
    archive = {}
    for kind, rows in (('individuals', found.individuals), ('groups', found.groups)):
        records[kind] = []
        for i, row in enumerate(rows):
            key = f'{kind}_{i}'
            record = dict(row, id=key)
            states[key] = record.pop('state')
            records[kind].append(record)
            if found.archive.get(row['archive_bin']) is row:
                archive[row['archive_bin']] = key
    metadata = dict(recipe=asdict(DISCOVERY), seed=seed, rules=params.tolist(),
                    proposals=found.proposals, oversize=found.oversize, events=found.events,
                    archive=archive, **records)
    manifest = json.dumps(metadata, allow_nan=False, indent=2)
    path.mkdir(parents=True)
    np.savez_compressed(path / 'states.npz', **states)
    (path / 'discovery.json').write_text(manifest + '\n')


def discover(
    params: ArrayLike,
    seed: int,
    *,
    batch_size: int = 4,
    workers: int = 0,
    scratch: Path | None = None,
    output: str | Path | None = None,
) -> Collection:
    """Search single-channel v1 rules with the frozen discovery recipe.

    Supply an ordered array of raw (m, s) pairs. The seed and row index select
    the random starts. Batching preserves source IDs. Each accepted record
    retains its float32 source crop in 'state' and its late replay measurements.
    The first individual to reach each compactness × deformation bin wins.
    Groups remain available for inspection outside the archive.

    Set workers to a positive count to parallelize extraction with a spawn
    pool and shared files in scratch. If supplied, output must be a new directory.
    """
    rules = np.asarray(params, dtype=np.float32)
    if rules.ndim != 2 or rules.shape[1] != 2 or not len(rules):
        raise ValueError('Expected a nonempty array of (m, s) pairs')
    if not np.isfinite(rules).all() or (rules[:, 1] <= 0).any():
        raise ValueError('Rules must be finite with positive growth widths')
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**31:
        raise ValueError('Expected an integer seed in [0, 2**31)')
    if batch_size < 1 or workers < 0:
        raise ValueError('Use a positive batch size and a nonnegative worker count')
    if output is not None:
        output = Path(output)
        if output.exists():
            raise FileExistsError(f'Output directory already exists at {output}')
    seed = int(seed)
    found = Collection()
    manager = ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn')) if workers else nullcontext()
    with manager as pool:
        for start in range(0, len(rules), batch_size):
            indices = np.arange(start, min(start + batch_size, len(rules)))
            evaluate_batch(DISCOVERY, rules, indices, seed, found, pool=pool, scratch=scratch,
                           replay_batch=min(4, len(indices)))
    if output is not None:
        _save(output, rules, seed, found)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--rule', nargs=2, type=float, metavar=('M', 'S'), action='append')
    source.add_argument('--rules', type=Path, help='CSV with m and s columns')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--scratch', type=Path)
    args = parser.parse_args()
    try:
        rules = args.rule
        if args.rules:
            with args.rules.open(newline='') as source_file:
                rules = [(row['m'], row['s']) for row in csv.DictReader(source_file)]
    except KeyError as error:
        parser.error(f'Missing column {error}')
    except OSError as error:
        parser.error(str(error))
    try:
        found = discover(rules, args.seed, batch_size=args.batch_size, workers=args.workers,
                         scratch=args.scratch, output=args.output)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f'{len(found.individuals)} individuals, {len(found.groups)} groups, {len(found.archive)} occupied bins')


if __name__ == '__main__':
    main()
