import os
import psutil
import time
import json
import math
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from multiprocessing import get_context
import logging
from absl import logging as absl_logging
from typing import Dict, Callable, List, Tuple
import jax
import jax.numpy as jnp
import numpy as np

from .cma_me import CmaMe
from .map_elites import GridArchive, GridSearch, MapElites
from . import core as leniax_core
from . import utils as leniax_utils
from . import loader as leniax_loader
from . import runner as leniax_runner
from . import helpers as leniax_helpers
from . import kernels as leniax_kernels
from . import initializations as leniax_init
from .constant import NB_STATS_STEPS
from .lenia import LeniaIndividual
from .statistics import build_compute_stats_fn

QDMetrics = Dict[str, Dict[str, list]]


def build_eval_lenia_config_mem_optimized_fn(
    qd_config: Dict,
    fitness_coef: float = 1.,
    fft: bool = True,
    *,
    staged: bool = False,
    screening_steps: int = 144,
) -> Callable:
    """Build a batched evaluator. The default runs every start for the full horizon.

    With staged evaluation the first pass rejects starts that have already failed.
    Surviving starts are replayed from frame zero with the original inputs. Custom
    update rules use the full pass because their random draws can depend on batch
    shape or the requested number of frames.
    """
    steps = qd_config['run_params']['max_run_iter']
    if steps < 1 or screening_steps < 1:
        raise ValueError("Simulation and screening lengths must be positive")
    world = qd_config['world_params']
    render = qd_config['render_params']
    slug = world.get('get_state_fn_slug', 'v1')
    K, mapping = leniax_kernels.get_kernels_and_mapping(
        qd_config['kernels_params'], render['world_size'], world['nb_channels'], world['R'], fft
    )
    update = leniax_helpers.build_update_fn(K.shape, mapping, slug, world.get('weighted_average', True), fft)
    compute_stats = build_compute_stats_fn(world, render)
    deterministic = (leniax_core.get_state, leniax_core.get_state_v2, leniax_core.get_state_simple)
    use_stages = staged and leniax_core.register[slug] in deterministic
    descriptors = _descriptor_names(qd_config)
    required = ('mass', 'channel_mass', 'mass_volume', *descriptors)

    def search_stats(*args, dt):
        # Returning only the stopping rules' inputs and requested descriptors lets
        # XLA eliminate unused reductions and histories from the scan.
        stats, shift, center, angle = compute_stats(*args, dt=dt)
        return {name: stats[name] for name in required}, shift, center, angle

    def evaluate(individuals: List[LeniaIndividual]) -> List[LeniaIndividual]:
        if not individuals:
            return []
        key, inputs = get_dynamic_args(qd_config, individuals, fft)

        def simulate(batch, length):
            stats, _ = leniax_runner.run_scan_mem_optimized(
                key, *batch, length, world['R'], update, search_stats if use_stages else compute_stats
            )
            return _summarize(stats, descriptors)

        if use_stages and screening_steps < steps:
            scores = _screen_and_replay(simulate, inputs, steps, screening_steps)
        else:
            scores = simulate(inputs, steps)
        return _apply_scores(individuals, scores, fitness_coef)

    return evaluate


def _screen_and_replay(simulate: Callable, inputs: Tuple, steps: int, cutoff: int) -> Dict:
    """Merge per-start scores without expanding short histories to the full horizon."""
    screened = simulate(inputs, cutoff)
    counts = screened['N']
    candidates, starts = np.where(counts == cutoff)
    survivors = len(candidates)
    if not survivors:
        return screened

    # Round up to bound the number of compiled shapes as survival rates change.
    # A dense batch uses the original inputs and avoids duplicating large kernels.
    bucket = 1 << (survivors - 1).bit_length()
    if bucket >= counts.size or survivors * 2 >= counts.size:
        return simulate(inputs, steps)

    rows = np.pad(candidates, (0, bucket - survivors), mode='edge')
    cols = np.pad(starts, (0, bucket - survivors), mode='edge')
    compact = (inputs[0][rows, cols][:, None], *(arg[rows] for arg in inputs[1:]))
    replayed = simulate(compact, steps)
    merged = {}
    for key, values in screened.items():
        merged[key] = values.copy()
        merged[key][candidates, starts] = replayed[key][:survivors, 0]
    return merged


def _descriptor_names(config: Dict) -> Tuple[str, ...]:
    return tuple(key.removeprefix('behaviours.') for key in config.get('phenotype', []) if key.startswith('behaviours.'))


@jax.jit
def _window_means(counts: jax.Array, histories: Dict) -> Dict:
    """Reduce valid pre-update frames to one value per candidate and start."""
    # Legacy archives can store the frame counts as floating point values.
    counts = counts.astype(jnp.int32)
    means = {'N': counts}
    for name, history in histories.items():
        # Collapse optional channel axes. Every history starts with [candidate, time, start].
        values = history.reshape(*history.shape[:3], -1).mean(axis=-1)
        width = min(NB_STATS_STEPS, values.shape[1])
        offsets = jnp.arange(width)[None, :, None]
        ends = counts[:, None, :]
        indices = jnp.maximum(0, ends - width) + offsets
        window = jnp.take_along_axis(values, indices, axis=1)
        total = jnp.where(indices < ends, window, 0.).sum(axis=1)
        means[name] = total / jnp.clip(counts, 1, width)
    return means


def _summarize(stats: Dict, descriptors: Tuple[str, ...]) -> Dict:
    # Transfer only counts and descriptor means, once per pass.
    return jax.device_get(_window_means(stats['N'], {name: stats[name] for name in descriptors}))


def _initial_states(config: Dict, key: jax.Array) -> Tuple[jax.Array, jax.Array]:
    starts = config['run_params']['nb_init_search']
    if starts < 1:
        raise ValueError("At least one initialization is required")
    channels = config['world_params']['nb_channels']
    size = config['render_params']['world_size']
    initialize = leniax_init.register[config['algo']['init_slug']]
    key, noise = initialize(key, starts * channels, size, config['world_params']['R'], config['kernels_params'][0]['gf_params'])
    return key, noise.reshape((starts, channels, *size))


def replay_initial_states(config: Dict) -> Tuple[jax.Array, jax.Array]:
    """Recreate the complete batch so each stored winning index selects its original state."""
    return _initial_states(config, jnp.asarray(config['algo']['init_rng_key'], dtype=jnp.uint32))


def get_dynamic_args(
    qd_config: Dict,
    leniax_sols: List[LeniaIndividual],
    fft: bool = True
) -> Tuple[jax.Array, Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
    """Prepare dynamic arguments to be used in parrallel simulations

    Args:
        qd_config: Leniax QD configuration
        leniax_sols: Candidate Leniax solutions
        fft: Set to ``True`` to use FFT optimization

    Returns:
        A 2-tuple representing a JAX PRNG key and a 5-tuple of the batch of simulation parameters of shape
        ``[N_sols, N_init, nb_channels, world_dims...]``
    """
    world_params = qd_config['world_params']
    nb_channels = world_params['nb_channels']
    R = world_params['R']

    render_params = qd_config['render_params']
    world_size = render_params['world_size']

    all_cells0 = []
    all_Ks = []
    all_gf_params = []
    all_kernels_weight_per_channel = []
    all_Ts = []
    for ind in leniax_sols:
        config = ind.get_config()
        kernels_params = config['kernels_params']

        K, mapping = leniax_kernels.get_kernels_and_mapping(kernels_params, world_size, nb_channels, R, fft)
        gf_params = mapping.get_gf_params()
        kernels_weight_per_channel = mapping.get_kernels_weight_per_channel()

        rng_key, cells0 = _initial_states(config, ind.rng_key)

        all_cells0.append(cells0)
        all_Ks.append(K)
        all_gf_params.append(gf_params)
        all_kernels_weight_per_channel.append(kernels_weight_per_channel)
        all_Ts.append(config['world_params']['T'])

    all_cells0_jnp = jnp.stack(all_cells0)  # add a dimension
    all_Ks_jnp = jnp.stack(all_Ks)
    all_gf_params_jnp = jnp.stack(all_gf_params)
    all_kernels_weight_per_channel_jnp = jnp.stack(all_kernels_weight_per_channel)
    all_Ts_jnp = jnp.stack(all_Ts)

    dynamic_args = (
        all_cells0_jnp,
        all_Ks_jnp,
        all_gf_params_jnp,
        all_kernels_weight_per_channel_jnp,
        all_Ts_jnp,
    )

    return rng_key, dynamic_args


def update_individuals(
    inds: List[LeniaIndividual],
    stats: Dict[str, jnp.ndarray],
    fitness_coef=1.,
) -> List[LeniaIndividual]:
    """Update Lenia individuals

    .. Warning::
        In the statistics dictionnary, the ``N`` statistic is of shape ``[N_sols, N_init]``.

    Args:
        inds: Evaluated Lenia individuals
        stats: ``Dict[str, [N_sols, nb_iter, N_init]]``
        fitness_coef: Multiply all returned fitness by this coefficient before ranking (mainly used to negate raw fitness values)

    Returns:
        Updated Lenia individuals
    """
    if not inds:
        return []
    descriptors = tuple(dict.fromkeys(name for ind in inds for name in _descriptor_names(ind.qd_config)))
    return _apply_scores(inds, _summarize(stats, descriptors), fitness_coef)


def _apply_scores(inds: List[LeniaIndividual], scores: Dict, fitness_coef: float) -> List[LeniaIndividual]:
    counts = scores['N']
    for i, ind in enumerate(inds):
        end = int(counts[i].max())
        winners = np.flatnonzero(counts[i] == end).tolist()
        ind.set_init_props(ind.rng_key, winners)
        ind.fitness = float(fitness_coef * end)

        # Descriptors use only valid frames, independent of fitness scaling.
        if 'phenotype' in ind.qd_config:
            config = ind.get_config()
            config['behaviours'] = {
                name: float(values[i, winners[0]]) for name, values in scores.items() if name != 'N'
            }
            ind.features = [leniax_utils.get_param(config, key) for key in ind.qd_config['phenotype']]

    return inds


def build_optimizer(config: Dict) -> GridSearch:
    """Use the configured search for simulations and benchmarks."""
    algorithm = config['algo'].get('algorithm', 'map_elites')
    if algorithm == 'cma_me':
        return CmaMe(config)
    if algorithm == 'map_elites':
        return MapElites(config)
    raise ValueError(f"Unknown search algorithm {algorithm!r}. Choose cma_me or map_elites.")


def run_qd_search(
    rng_key: jax.Array,
    qd_config: Dict,
    optimizer: GridSearch,
    fitness_domain: Tuple[int, int],
    eval_fn: Callable,
    log_freq: int = 1,
    n_workers: int = -1,
) -> QDMetrics:
    """Evaluate each batch together (-1), serially (0), or with a worker pool (>0)."""
    budget = qd_config['algo']['budget']
    low, high = fitness_domain
    if budget < 1 or log_freq < 1 or low >= high:
        raise ValueError('Expected a positive budget, logging interval and fitness range')
    archive = optimizer.archive
    metrics: QDMetrics = {name: {'x': [0], 'y': [0]} for name in (
        'QD Score', 'Max Score', 'Archive Size', 'Archive Coverage'
    )}

    for iteration, start in enumerate(range(0, budget, optimizer.batch_size), 1):
        t0 = time.perf_counter()
        genes = optimizer.ask(min(optimizer.batch_size, budget - start))
        rng_key, *keys = jax.random.split(rng_key, 1 + len(genes))
        candidates = [LeniaIndividual(qd_config, key, row) for key, row in zip(keys, genes)]
        if n_workers == -1:
            scored = eval_fn(candidates)
        elif n_workers == 0:
            scored = list(map(eval_fn, candidates))
        else:
            with get_context("spawn").Pool(processes=n_workers) as pool:
                scored = pool.map(eval_fn, candidates)
        fitness = [ind.fitness for ind in scored]
        features = [ind.features for ind in scored]
        optimizer.tell(fitness, features, [ind.get_config() for ind in scored])

        if iteration % log_freq and start + len(genes) < budget:
            continue
        scores = np.asarray([elite.fitness for elite in archive.elites.values()])
        # Normalize the total by the capacity of the grid, including empty bins.
        values = {
            'QD Score': float((scores - low).sum()) / (high - low) / math.prod(archive.shape),
            'Max Score': float(scores.max()),
            'Archive Size': len(scores),
            'Archive Coverage': 100 * archive.coverage,
        }
        for name, value in values.items():
            metrics[name]['x'].append(iteration)
            metrics[name]['y'].append(value)
        save_all(iteration, archive, fitness_domain, fitness, features)
        logging.info("Generation %d, %d/%d candidates, %.2f%% coverage, best %.4f, %.2fs",
                     iteration, start + len(genes), budget, 100 * archive.coverage, scores.max(), time.perf_counter() - t0)

    return metrics


def load_qd_grid_and_config(grid_fullpath: str) -> Tuple[GridArchive, Dict]:
    """Load a search grid from JSON and its simulation configuration."""
    archive = GridArchive.load(grid_fullpath)
    return archive, archive.qd_config


def render_best(grid: GridArchive, fitness_threshold: float):
    """Replay saved winning starts with fitness at or above the threshold."""
    key = leniax_utils.seed_everything(grid.qd_config['run_params']['seed'])
    bests = []
    for elite in grid.elites.values():
        if elite.fitness >= fitness_threshold:
            key, subkey = jax.random.split(key)
            bests.append(LeniaIndividual(elite.metadata, subkey, elite.solution))
    if bests:
        workers = max(1, (psutil.cpu_count(logical=False) or 1) - 1)
        with get_context('spawn').Pool(processes=min(workers, len(bests))) as pool:
            pool.map(render_found_lenia, enumerate(bests))


def render_found_lenia(enum_lenia: Tuple[int, LeniaIndividual]):
    """Render one Lenia

    Args:
        enum_lenia: A 2-tuple representing and index and a Lenia individual.
    """
    # This function is usually called in forked processes, before launching any JAX code
    # We silent it
    # Disable JAX logging https://abseil.io/docs/python/guides/logging
    absl_logging.set_verbosity(absl_logging.ERROR)

    id_lenia, lenia = enum_lenia
    padded_id = str(id_lenia).zfill(4)
    config = lenia.get_config()

    if 'init_rng_key' in config['algo']:
        rng_key, init_noises = replay_initial_states(config)

        for idx in config['algo']['best_init_idxs']:
            save_dir = os.path.join(os.getcwd(), f"c-{padded_id}", str(idx).zfill(2))
            if os.path.isdir(save_dir):
                logging.info(f"Folder for id: {padded_id}, alreaady exist. Passing")
                # If the lenia folder already exists at that path, we consider the work alreayd done
                continue
            leniax_utils.check_dir(save_dir)
            config['run_params']['init_cells'] = init_noises[idx]

            start_time = time.time()
            rng_key, subkey = jax.random.split(rng_key)
            all_cells, _, _, stats_dict = leniax_helpers.init_and_run(subkey, config, use_init_cells=True, with_jit=True, fft=True, stat_trunc=True)
            if not len(all_cells):
                logging.info('No valid frames for this initial state.')
                continue
            all_cells = all_cells[:, 0]
            total_time = time.time() - start_time

            nb_iter_done = len(all_cells)
            logging.info(
                f"[{padded_id}] - {nb_iter_done} frames made in {total_time} seconds: {nb_iter_done / total_time} fps"
            )
            config['run_params']['init_cells'] = leniax_loader.compress_array(all_cells[0])
            config['run_params']['cells'] = leniax_loader.compress_array(leniax_utils.center_and_crop(all_cells[-1]))
            leniax_utils.save_config(save_dir, config)

            leniax_helpers.dump_assets(save_dir, config, all_cells, stats_dict)
    else:
        raise NotImplementedError('You should use v1 version of the library to render QD results of that version')


###
# QD Viz
###


def save_ccdf(archive: GridArchive, fullpath: str):
    """Plot how many occupied bins reach each fitness threshold."""
    scores = np.sort([e.fitness for e in archive.elites.values()])
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.step(scores, np.arange(len(scores), 0, -1), where='pre')
    ax.set(xlabel='Fitness', ylabel='Bins at or above threshold', title='Archive fitness')
    fig.savefig(fullpath)
    plt.close(fig)


def save_metrics(metrics: QDMetrics, save_dir: str):
    """Save one plot per metric and the numerical history."""
    for name, values in metrics.items():
        fig, ax = plt.subplots()
        ax.plot(values["x"], values["y"])
        ax.set(title=name, xlabel="Generation")
        fig.savefig(os.path.join(save_dir, f"{name}.png"))
        plt.close(fig)
    with open(os.path.join(save_dir, 'metrics.json'), 'w') as file:
        json.dump(metrics, file, indent=2)


def save_heatmap(archive: GridArchive, fitness_domain: Tuple, fullpath: str):
    """Plot the best fitness in each 2D bin. Empty bins remain blank."""
    values = np.full(archive.shape, np.nan)
    for index, elite in archive.elites.items():
        values[index] = elite.fitness
    x, y = zip(archive.lower_bounds, archive.upper_bounds)
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(values.T, origin='lower', extent=(*x, *y), aspect='auto', interpolation='nearest',
                      vmin=fitness_domain[0], vmax=fitness_domain[1], cmap='magma')
    fig.colorbar(image, ax=ax, label='Fitness')
    ax.set(title='CMA-ME' if archive.algorithm == 'cma_me' else 'MAP-Elites', xlabel='Behavior 1', ylabel='Behavior 2')
    fig.tight_layout()
    fig.savefig(fullpath)
    plt.close(fig)


def save_parallel_axes_plot(archive: GridArchive, fitness_domain: Tuple, fullpath: str):
    """Plot normalized elite descriptors on parallel axes."""
    fig, ax = plt.subplots(figsize=(8, 6))
    elites = sorted(archive.elites.values(), key=lambda e: e.fitness)
    low, high = archive.lower_bounds, archive.upper_bounds
    normalized = (np.asarray([e.features for e in elites]) - low) / (high - low)
    x = np.arange(len(low))
    segments = np.stack([np.broadcast_to(x, normalized.shape), normalized], axis=-1)
    lines = LineCollection(segments, cmap="magma", alpha=0.8)
    lines.set_array(np.asarray([e.fitness for e in elites]))
    lines.set_clim(*fitness_domain)
    ax.add_collection(lines)
    ax.set_xticks(x, [f"behavior_{i} [{lo:g}, {hi:g}]" for i, (lo, hi) in enumerate(zip(low, high))])
    ax.set(xlim=(0, max(1, len(x) - 1)), ylim=(0, 1), ylabel="Fraction of behavior range")
    fig.colorbar(lines, ax=ax, orientation="horizontal", label="Fitness")
    fig.tight_layout()
    fig.savefig(fullpath)
    plt.close(fig)


def save_all(iteration: int, archive: GridArchive, fitness_domain: Tuple, fitness: List, features: List):
    """Keep a single latest archive and plot each sampled population beside its grid."""
    archive.save('final.json')
    if len(archive.shape) != 2:
        return
    prefix = f'{iteration:04d}'
    save_heatmap(archive, fitness_domain, f'{prefix}-archive_heatmap.png')
    x, y = zip(archive.lower_bounds, archive.upper_bounds)
    fig, ax = plt.subplots(figsize=(8, 6))
    fx, fy = np.asarray(features).T
    points = ax.scatter(fx, fy, c=fitness, cmap='magma', vmin=fitness_domain[0], vmax=fitness_domain[1])
    fig.colorbar(points, ax=ax, label='Fitness')
    ax.set(xlim=x, ylim=y, title=f'Generation {iteration}', xlabel='Behavior 1', ylabel='Behavior 2')
    fig.tight_layout()
    fig.savefig(f'{prefix}-samples.png')
    plt.close(fig)


def save_search_results(archive: GridArchive, fitness_domain: Tuple, metrics: QDMetrics):
    """Finish a search in the current Hydra output directory."""
    from .video import render_qd_search

    leniax_utils.save_config(os.getcwd(), archive.qd_config)
    save_metrics(metrics, os.getcwd())
    save_ccdf(archive, 'archive_ccdf.png')
    save_parallel_axes_plot(archive, fitness_domain, 'archive_parallel_plot.png')
    if len(archive.shape) == 2:
        save_heatmap(archive, fitness_domain, 'archive_heatmap.png')
        render_qd_search('qd_search.mp4')


###
# QD Debug
###
def rastrigin(pos: jnp.ndarray, A: float = 10.):
    """Values are expected to be between [0, 1]"""
    assert len(pos.shape) == 3
    assert pos.shape[-1] == 2

    pi2 = 2 * math.pi

    scaled_pos = 8 * pos - 4
    z = jnp.sum(scaled_pos**2 - A * jnp.cos(pi2 * scaled_pos), axis=-1)

    return 2 * A + z


def eval_debug(ind: LeniaIndividual, fitness_coef=1.):
    """Debugging evaluation function """
    # This function is usually called in forked processes, before launching any JAX code
    # We silent it
    # Disable JAX logging https://abseil.io/docs/python/guides/logging
    absl_logging.set_verbosity(absl_logging.ERROR)

    fitness = fitness_coef * rastrigin(jnp.array(ind.params)[jnp.newaxis, jnp.newaxis, :]).squeeze()
    features = [ind.params[0] * 8 - 4, ind.params[1] * 8 - 4]

    ind.fitness = fitness
    ind.features = features

    return ind
