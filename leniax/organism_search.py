"""Discover independently viable organisms in a batch of single-channel v1 rules."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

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
