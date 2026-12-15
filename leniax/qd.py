"""Evolutionary rule search with independent organism extraction and archive feedback."""

from __future__ import annotations

import json
import logging
import math
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Tuple

import jax
import numpy as np

from . import utils
from .behavior import signal_bounds
from .cma_me import CmaMe
from .discovery import RADIUS, TIME, RuleFamily
from .lenia import LeniaIndividual
from .map_elites import Discovery, GridSearch, MapElites
from .organism_replay import BINS, archive_features
from .organism_search import DISCOVERY, Collection, DiscoveryWriter, evaluate_batch


def search_devices(backend: str = 'auto', count: int | str = 1) -> Tuple[jax.Device, ...]:
    """Select devices on this machine. An explicit backend never falls back to CPU."""
    if backend == 'auto':
        default = jax.default_device.value
        if isinstance(default, str):
            backend = default
        elif default is not None and count == 1:
            return (default,)
    try:
        local = jax.local_devices(backend=None if backend == 'auto' else backend)
    except RuntimeError as error:
        raise ValueError(f"No local JAX devices for {backend!r}: {error}") from error
    if count == 'all':
        count = len(local)
    if isinstance(count, str) and count.isdecimal():
        count = int(count)
    if type(count) is not int or not 1 <= count <= len(local):
        raise ValueError(f"Choose 'all' or 1 to {len(local)} local {backend} devices, got {count!r}")
    return tuple(local[:count])


def build_optimizer(config: dict) -> GridSearch:
    """Use the configured search for simulations and benchmarks."""
    algorithm = config['algo'].get('algorithm', 'map_elites')
    if algorithm == 'cma_me':
        return CmaMe(config)
    if algorithm == 'map_elites':
        return MapElites(config)
    raise ValueError(f"Unknown search algorithm {algorithm!r}. Choose cma_me or map_elites.")


def _family(config: dict) -> RuleFamily | None:
    """Compile shared filters once. Only growth, mixing weights and T may evolve."""
    world, run = config['world_params'], config['run_params']
    if (tuple(config['render_params']['world_size']) != DISCOVERY.shape or world['R'] != RADIUS
            or run['nb_init_search'] != DISCOVERY.starts or run['max_run_iter'] != 4096):
        raise ValueError('Discovery uses 32 starts at 128², R=13 and 4096 isolated steps')
    axes = ['behaviours.compactness', 'behaviours.deformation']
    grid = config['grid']
    if (config['phenotype'] != axes or grid['shape'] != [BINS, BINS] or grid['features_domain'] != [[0, 1]] * 2
            or grid.get('signal_bounds') != [signal_bounds(axis, BINS) for axis in axes]):
        raise ValueError('Discovery uses a 16 × 16 compactness × deformation archive')
    if any(k['k_slug'] != 'circle_2d' or k['k_params'][0] != 1 for k in config['kernels_params']):
        raise ValueError('Discovery requires circular kernels with interaction radius R=13')
    # Each input needs a growth mean for initialization. Weighted updates
    # also need at least one incoming weight for every output channel.
    channels = set(range(world['nb_channels']))
    inputs = {k['c_in'] for k in config['kernels_params']}
    outputs = {k['c_out'] for k in config['kernels_params']}
    if not channels or inputs != channels or not outputs <= channels or (world['weighted_average'] and outputs != channels):
        raise ValueError('Kernel routing must cover every input and weighted output channel using valid channel IDs')
    genes = {gene['key'] for gene in config['genotype']}
    allowed = {f'kernels_params.{i}.{key}' for i in range(len(config['kernels_params']))
               for key in ('gf_params.0', 'gf_params.1', 'h')}
    if not genes <= allowed | {'world_params.T'}:
        raise ValueError('Only growth parameters, kernel weights and T can vary within a rule family')
    family = RuleFamily.from_config(config)
    # Share the exact two-parameter representation with standalone discovery.
    if (family.channels == 1 and family.version == 'v1' and family.weighted and world['T'] == TIME
            and genes == {'kernels_params.0.gf_params.0', 'kernels_params.0.gf_params.1'}
            and len(family.kernels) == 1):
        kernel = family.kernels[0]
        if (kernel['k_slug'], kernel['k_params'], kernel['kf_slug'], kernel['kf_params'], kernel['gf_slug'], kernel['h']) == (
                'circle_2d', [1, [1.]], 'poly_quad', [4], 'poly_quad4', 1):
            return None
    return family


def decode_rules(config, genes, family):
    """Decode normalized optimizer proposals in the simulator's filter order."""
    rules = []
    for solution in genes:
        candidate = LeniaIndividual(config, None, solution.tolist()).get_config()
        kernels = sorted(candidate['kernels_params'], key=lambda k: k['c_in'])
        rule = [v for k in kernels for v in k['gf_params']]
        if family is not None:
            rule.extend(k['h'] for k in kernels)
            rule.append(candidate['world_params']['T'])
        rules.append(rule)
    params = np.asarray(rules, np.float32)
    if not np.isfinite(params).all():
        raise ValueError('Decoded rule parameters must be finite')
    return params


def _evaluate(params, ids, seed, family, devices, threads, pool, scratch, chunk_size):
    """Use stable global rule IDs. Merge device results in proposal order."""
    def chunk(device, indices):
        found = Collection()
        with jax.default_device(device):
            evaluate_batch(DISCOVERY, params, indices, seed, found, pool=pool, scratch=scratch,
                           replay_batch=min(4, max(1, len(indices) // 8)), family=family, keep_clips=True)
        return found

    # Boundary mutations can give a zero width, time constant or weight
    # denominator. Keep their feedback slots empty without simulating NaNs.
    kernels = family.kernels if family is not None else []
    n = len(kernels) or 1
    rules = params[ids]
    valid = (rules[:, 1:2*n:2] > 0).all(axis=1)
    if family is not None:
        valid &= rules[:, -1] > 0
        if family.weighted:
            outputs = np.asarray([k['c_out'] for k in kernels])
            weights = rules[:, 2*n:3*n]
            for channel in range(family.channels):
                valid &= weights[:, outputs == channel].sum(axis=1) != 0
    ids = ids[valid]
    size = min(chunk_size, max(1, math.ceil(len(ids) / len(devices))))
    batch = Collection()
    for first in range(0, len(ids), size * len(devices)):
        jobs = []
        for i, device in enumerate(devices):
            j = first + i * size
            indices = ids[j:j + size]
            if len(indices):
                jobs.append(threads.submit(chunk, device, indices))
        for job in jobs:
            part = job.result()
            batch.individuals.extend(part.individuals)
            batch.groups.extend(part.groups)
            batch.events.extend(part.events)
            batch.oversize += part.oversize
            batch.proposals += part.proposals
    return batch


def score_organisms(found: Collection, first: int, genes: np.ndarray):
    """Reward repeatable discovery without giving credit for clones within a start."""
    starts = defaultdict(set)
    for row in found.individuals:
        starts[row['rule'], row['archive_bin']].add(row['start'])
    for row in found.individuals:
        hits = len(starts[row['rule'], row['archive_bin']])
        row.update(recovered_starts=hits, fitness=hits / DISCOVERY.starts, features=archive_features(row),
                   solution=genes[row['rule'] - first].tolist())


def feedback(found: Collection, first: int, count: int) -> list[list[Discovery]]:
    """One list per proposal, including explicit failures, in the original ask order."""
    groups: list[list[Discovery]] = [[] for _ in range(count)]
    for row in found.individuals:
        groups[row['rule'] - first].append(Discovery(row['fitness'], row['features'], {'id': row['id']}))
    return groups


def run_qd_search(config: dict, output: Path, *, devices=None, workers=0, scratch=None, chunk_size=None, log_freq=1) -> dict:
    """Spend a rule budget with one optimizer update per generation, including partial batches."""
    devices = tuple(search_devices() if devices is None else devices)
    if not devices or len(set(devices)) != len(devices) or len({d.platform for d in devices}) != 1:
        raise ValueError('Choose distinct devices on one backend')
    algo = config['algo']
    budget, seed = algo['budget'], config['run_params']['seed']
    if type(budget) is not int or budget < 1 or type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError('Use a positive rule budget and a nonnegative 31-bit integer seed')
    if (type(workers) is not int or workers < 0 or type(log_freq) is not int or log_freq < 1
            or (chunk_size is not None and (type(chunk_size) is not int or chunk_size < 1))):
        raise ValueError('Invalid extraction workers, log frequency or chunk size')
    family = _family(config)
    optimizer = build_optimizer(config)
    archive = optimizer.archive
    metrics: dict = {'algorithm': optimizer.algorithm, 'seed': seed, 'generations': []}
    params = np.empty((budget, 2 if family is None else 3 * len(family.kernels) + 1), np.float32)
    successes = 0
    with ExitStack() as stack:
        writer = stack.enter_context(DiscoveryWriter(output, seed, optimizer.algorithm))
        threads = stack.enter_context(ThreadPoolExecutor(max_workers=len(devices)))
        pool = None
        if workers:
            pool = stack.enter_context(ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn')))
        utils.save_config(str(output), config)
        for iteration, first in enumerate(range(0, budget, optimizer.batch_size), 1):
            genes = optimizer.ask(min(optimizer.batch_size, budget - first))
            end = first + len(genes)
            params[first:end] = decode_rules(config, genes, family)
            found = _evaluate(params, np.arange(first, end), seed, family, devices, threads, pool, scratch,
                              chunk_size or 16)
            score_organisms(found, first, genes)
            writer.append(found)
            candidates = feedback(found, first, len(genes))
            outcomes = optimizer.tell(candidates)
            successes += sum(bool(c) for c in candidates)
            record = dict(evaluations=end, archive_bins=len(archive.elites), coverage=archive.coverage,
                          individuals=len(writer.metadata['individuals']), groups=len(writer.metadata['groups']),
                          successful_rules=successes, qd_score=sum(e.fitness for e in archive.elites.values()),
                          new_bins=sum(o.new_bins for o in outcomes), improved_bins=sum(o.improved_bins for o in outcomes))
            metrics['generations'].append(record)
            if iteration % log_freq == 0 or end == budget:
                logging.info('%s · %d/%d rules · %d individuals · %d occupied bins',
                             optimizer.algorithm, end, budget, record['individuals'], record['archive_bins'])
                (output / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False) + '\n')
        winners = {'-'.join(map(str, cell)): elite.metadata['id'] for cell, elite in archive.elites.items()}
        writer.finish(params, winners, family=asdict(family) if family else None)
    return metrics
