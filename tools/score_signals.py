"""Replay completed behavioral searches and count occupied cells on one fixed evaluation grid.

Run python -m tools.score_signals --output outputs/signals-pilot --device gpu.
Supply explicit final.json paths to score a subset into a separate output folder.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import jax
import numpy as np

from leniax import atlas_replay, helpers, kernels, qd, runner, statistics, utils
from leniax.behavior import MOTION, clip_signals
from leniax.lenia import LeniaIndividual
from leniax.map_elites import GridArchive
from tools.analyze_archive_axes import components


def evaluation_cell(clip, radius):
    """Use the 021 bright contours and 64-step change measure on samples four steps apart.

    Eight bins per axis give 4,096 cells. Map area in [0, 10 R²] by square
    root and perimeter²/area in [16, 1024] logarithmically, clipping outliers.
    Relative change and the largest connected area's share both span [0, 1].
    """
    x = clip[::2].astype(np.float32) / 255
    mask = x > .5
    area = mask.sum((1, 2))
    perimeter = sum(np.count_nonzero(mask != np.roll(mask, 1, axis=k), axis=(1, 2)) for k in (1, 2))
    roughness = np.mean(perimeter**2 / np.maximum(area, 1))
    change = np.abs(x[16:] - x[:-16]).sum((1, 2)) / np.maximum((x[16:] + x[:-16]).sum((1, 2)), 1e-12)
    bodies, largest = zip(*(components(frame) for frame in x[::8]))
    coords = [np.sqrt(area.mean() / (10 * radius**2)), np.log2(max(roughness, 16) / 16) / 6,
              change.mean(), np.mean(largest)]
    cell = tuple(np.clip(np.asarray(coords) * 8, 0, 7).astype(int))
    return cell, bodies[len(bodies) // 2] >= 2


def _robustness(cfg, winners, batch_size):
    """Extend the exact starts and independently test regeneration per saved elite."""
    world, render = cfg['world_params'], cfg['render_params']
    horizon = cfg['run_params']['max_run_iter']
    if cfg['algo'].get('fft', True) is not True or world['get_state_fn_slug'] != 'v1':
        raise ValueError('Validation expects the base v1 full FFT preset')
    kernel, mapping = kernels.get_kernels_and_mapping(cfg['kernels_params'], render['world_size'], world['nb_channels'], world['R'], True)
    update = helpers.build_update_fn(kernel.shape, mapping, 'v1', world['weighted_average'], True)
    compute = statistics.build_compute_stats_fn(world, render, descriptors=())
    keys = jax.random.split(jax.random.PRNGKey(42), len(winners))
    persistent = regenerated = 0
    for start in range(0, len(winners), batch_size):
        batch = winners[start:start + batch_size]
        n = len(batch)
        padded = batch + [batch[-1]] * (batch_size - n)
        cells, *params = atlas_replay._winning_inputs(cfg, padded, True, kernel)
        stats, _ = runner.run_scan_mem_optimized(keys[0], cells[:, None], *params, 4096, world['R'], update, compute)
        persistent += int(np.sum(np.asarray(stats['N'])[:n] == 4096))

        individuals = [LeniaIndividual(cfg, key, e.solution) for key, e in zip(keys[start:start + n], batch)]
        key, inputs = qd.get_dynamic_args(cfg, individuals + [individuals[-1]] * (batch_size - n), True, base_kernel=kernel)
        stats, _ = runner.run_scan_mem_optimized(key, *inputs, horizon, world['R'], update, compute)
        regenerated += int(np.sum((np.asarray(stats['N'])[:n] == horizon).any(1)))
    return dict(persistent_4096=persistent, regenerated=regenerated)


def _candidate_keys(cfg):
    """Recreate the ordered candidate keys, including the last partial batch."""
    algo = cfg['algo']
    key = utils.seed_everything(cfg['run_params']['seed'])
    full, tail = divmod(algo['budget'], algo['batch_size'])

    def split(key, _):
        keys = jax.random.split(key, 1 + algo['batch_size'])
        return keys[0], keys[1:]

    key, keys = jax.lax.scan(split, key, None, length=full)
    prefix = np.asarray(keys).reshape(-1, 2)
    if tail:
        prefix = np.concatenate((prefix, np.asarray(jax.random.split(key, 1 + tail))[1:]))
    return prefix


def _cutoff_winners(grid, cutoff):
    """A full-length winner persists because an equal score never replaces it."""
    cfg = grid.qd_config
    horizon = cfg['run_params']['max_run_iter']
    keys = _candidate_keys(cfg)
    if not 0 < cutoff <= len(keys):
        raise ValueError('Cutoff must be positive and within the configured budget')
    order = {tuple(key): i for i, key in enumerate(keys.tolist(), 1)}
    if len(order) != len(keys):
        raise ValueError('Cannot recover discovery order with duplicate random keys')
    entries = [(order[tuple(e.metadata['algo']['init_rng_key'])], e) for e in grid.elites.values()]
    if max((i for i, _ in entries), default=0) < cutoff:
        raise ValueError('Checkpoint does not prove the requested cutoff was reached')
    return [e for i, e in entries if i <= cutoff and e.fitness == horizon]


def score(path, batch_size, validate=False, cutoff=None):
    # final.json is also written at intermediate checkpoints.
    metrics = path.with_name('metrics.json')
    if cutoff is None and not metrics.is_file():
        raise ValueError(f'Incomplete search, missing {metrics}')
    grid = GridArchive.load(path)
    cfg = grid.qd_config
    run, algo = cfg['run_params'], cfg['algo']
    horizon = run['max_run_iter']
    if horizon < 128:
        raise ValueError('The evaluation needs the final 128 simulation steps')
    if cutoff is None:
        history = json.loads(metrics.read_text())['Archive Size']
        if history['x'][-1] != math.ceil(algo['budget'] / algo['batch_size']) or history['y'][-1] != len(grid.elites):
            raise ValueError(f'Incomplete or inconsistent search at {path}')
        winners = [e for e in grid.elites.values() if e.fitness == horizon]
    else:
        winners = _cutoff_winners(grid, cutoff)
    budget = algo['budget'] if cutoff is None else cutoff
    early_keys = set(map(tuple, _candidate_keys(cfg)[:3 * budget // 4]))
    cells, early_cells = set(), set()
    counts = dict(verified=0, movers=0, stationary=0, uncertain=0, multipart=0, motion_bin_changes=0)
    for elite, clip, _, _, _ in atlas_replay.replay(cfg, winners, frames=64, stride=2, batch_size=batch_size):
        if not len(clip):  # Lifetime changed on replay.
            continue
        world = elite.metadata['world_params']
        cell, multipart = evaluation_cell(clip, world['R'])
        cells.add(cell)
        if tuple(elite.metadata['algo']['init_rng_key']) in early_keys:
            early_cells.add(cell)
        counts['verified'] += 1
        counts['multipart'] += int(multipart)
        # A weak match at lag 32 is uncertain. Motion never enters the evaluation cell.
        signals = clip_signals(clip, 2, world['R'], world['T'])
        speed = signals['coherent_speed']
        counts['uncertain' if speed is None else 'movers' if speed > 0 else 'stationary'] += 1
        replayed = elite.features.copy()
        for i, axis in enumerate(cfg['phenotype']):
            name = axis.removeprefix('behaviours.')
            if name in MOTION:
                value = signals[name]
                raw = -1. if value is None else value
                if cfg['grid'].get('signal_bounds') is not None:
                    lo, hi = cfg['grid']['signal_bounds'][i]
                    raw = (raw - lo) / (hi - lo)
                replayed[i] = raw
        counts['motion_bin_changes'] += int(grid.get_index(replayed) != grid.get_index(elite.features))
    if validate:
        counts.update(_robustness(cfg, winners, batch_size))
    return dict(experiment=path.parent.parent.name, seed=run['seed'], budget=budget, horizon=horizon,
                occupied=len(grid.elites) if cutoff is None else None, survivors=len(winners),
                common_cells=len(cells), final_quarter=len(cells - early_cells), **counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/signals-pilot'), help='Folder for scores.csv')
    parser.add_argument('--device', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--validate', action='store_true', help='Replay winners to 4,096 and test fresh starts')
    parser.add_argument('--cutoff', type=int, help='Reconstruct only full-length winners through this candidate number from saved checkpoints')
    parser.add_argument('archives', type=Path, nargs='*', help='Defaults to E*/seed-*/final.json inside the output folder')
    args = parser.parse_args()
    paths = args.archives or [folder / 'final.json' for folder in sorted(args.output.glob('E*/seed-*/'))]
    if not paths:
        parser.error('No archives found')
    rows = []
    with jax.default_device(qd.search_devices(args.device)[0]):
        for path in paths:
            row = score(path, args.batch_size, args.validate, args.cutoff)
            print(row, flush=True)
            rows.append(dict(**row, replay_device=args.device))
    args.output.mkdir(exist_ok=True, parents=True)
    filename = 'scores.csv' if args.cutoff is None else f'scores-{args.cutoff}.csv'
    with (args.output / filename).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
