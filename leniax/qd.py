import os
import psutil
import time
import json
import math
from concurrent.futures import ThreadPoolExecutor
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


def _cpu_scores(pool: ThreadPoolExecutor, simulate: Callable, inputs: Tuple, descriptors: Tuple[str, ...]) -> Dict:
    """Schedule independent starts so long-lived creatures do not stall a batch."""
    # CPU views avoid launching JAX indexing operations for every start.
    cells, *parameters = jax.device_get(inputs)
    shape = cells.shape[:2]
    device = inputs[0].device

    def run_one(index):
        row, col = index
        with jax.default_device(device):
            return jax.device_get(simulate(cells[row, col], *(arg[row] for arg in parameters)))

    counts, means = zip(*pool.map(run_one, np.ndindex(shape)))
    features = np.asarray(means).reshape(*shape, len(descriptors))
    return {'N': np.asarray(counts).reshape(shape), **{name: features[..., i] for i, name in enumerate(descriptors)}}


def _device_chunks(size: int, devices: int, offset: int, limit: int | None):
    """Keep screening groups together and use every device with work available."""
    if limit is not None and size >= devices * limit:
        for start in range(offset * limit, size, devices * limit):
            yield slice(start, start + limit)
    else:
        # Less than one full chunk per device. Distribute the remainder
        # evenly, e.g. five candidates on four devices become 2, 1, 1, 1.
        width, remainder = divmod(size, devices)
        start = offset * width + min(offset, remainder)
        if start < size:
            yield slice(start, start + width + int(offset < remainder))


def build_eval_lenia_config_mem_optimized_fn(
    qd_config: Dict,
    fitness_coef: float = 1.,
    fft: leniax_kernels.FFTMode = True,
    *,
    staged: bool = False,
    screening_steps: int = 144,
    devices: Tuple[jax.Device, ...] | None = None,
    chunk_size: int | None = None,
    workers: int = 1,
) -> Callable:
    """Build a batched evaluator. The default runs every start for the full horizon.

    Split a generation across local devices, preparing at most chunk_size
    candidates per device at a time. Staged batches replay only survivors.
    On a single CPU device workers > 1 instead schedules independent starts
    with exact early stopping. Custom updates retain their full random stream.
    """
    steps = qd_config['run_params']['max_run_iter']
    if steps < 1 or screening_steps < 1:
        raise ValueError("Simulation and screening lengths must be positive")
    if devices is None:
        devices = search_devices()
    if not devices or len(set(devices)) != len(devices) or any(
        d.platform != devices[0].platform or d.process_index != jax.process_index() for d in devices
    ):
        raise ValueError("Select distinct local devices from one JAX backend")
    if type(workers) is not int or workers < 1 or (chunk_size is not None and (type(chunk_size) is not int or chunk_size < 1)):
        raise ValueError("Workers and chunk size must be positive integers")
    if workers > 1 and (len(devices) != 1 or devices[0].platform != 'cpu'):
        raise ValueError("Multiple workers require a single CPU device")
    world = qd_config['world_params']
    render = qd_config['render_params']
    slug = world.get('get_state_fn_slug', 'v1')
    with jax.default_device(devices[0]):
        K, mapping = leniax_kernels.get_kernels_and_mapping(
            qd_config['kernels_params'], render['world_size'], world['nb_channels'], world['R'], fft
        )
        compute_stats = build_compute_stats_fn(world, render)
    kernels = {device: jax.device_put(K, device) for device in devices}
    update = leniax_helpers.build_update_fn(K.shape, mapping, slug, world.get('weighted_average', True), fft)
    deterministic = (leniax_core.get_state, leniax_core.get_state_v2, leniax_core.get_state_simple)
    independent = leniax_core.register[slug] in deterministic
    use_stages = staged and independent
    descriptors = _descriptor_names(qd_config)
    required = ('mass', 'channel_mass', 'mass_volume', *descriptors)

    def search_stats(*args, dt):
        # Returning only the stopping rules' inputs and requested descriptors lets
        # XLA eliminate unused reductions and histories from the scan.
        stats, shift, center, angle = compute_stats(*args, dt=dt)
        return {name: stats[name] for name in required}, shift, center, angle

    run_one = leniax_runner.build_run_until_failure(update, compute_stats, steps, descriptors)

    def batch_scores(key, batch, length):
        stats, _ = leniax_runner.run_scan_mem_optimized(
            key, *batch, length, world['R'], update, search_stats if use_stages else compute_stats
        )
        return _window_means(stats['N'], {name: stats[name] for name in descriptors})

    # Keep the final cells and full histories inside the compiled computation.
    # Leave the full reference runner available for profiling and comparisons.
    score = jax.jit(batch_scores, static_argnums=2) if use_stages else batch_scores

    def evaluate_chunk(chunk, device, shared_key, pool):
        key, inputs = get_dynamic_args(qd_config, chunk, fft, base_kernel=kernels[device])
        if shared_key is not None:
            key = jax.device_put(shared_key, device)

        def simulate(batch, length):
            return jax.device_get(score(key, batch, length))

        if pool is not None:
            scores = _cpu_scores(pool, run_one, inputs, descriptors)
        elif use_stages and screening_steps < steps:
            scores = _screen_and_replay(simulate, inputs, steps, screening_steps)
        else:
            scores = simulate(inputs, steps)
        _apply_scores(chunk, scores, fitness_coef)
        for ind in chunk:
            if fft is not True or 'fft' in ind.qd_config['algo']:
                ind.qd_config['algo']['fft'] = fft

    def evaluate(individuals: List[LeniaIndividual]) -> List[LeniaIndividual]:
        if not individuals:
            return []
        # Custom updates share the last candidate's post-initialization key
        # across the original vmap. Preserve it even when the batch is split.
        shared_key = None
        if not independent and (len(devices) > 1 or (chunk_size is not None and chunk_size < len(individuals))):
            last = individuals[-1]
            with jax.default_device(devices[0]):
                shared_key, _ = _initial_states(last.get_config(), jax.device_put(last.rng_key, devices[0]))

        def evaluate_device(device, offset, pool=None):
            with jax.default_device(device):
                for section in _device_chunks(len(individuals), len(devices), offset, chunk_size):
                    evaluate_chunk(individuals[section], device, shared_key, pool)

        if len(devices) > 1:
            # One independent queue per device. No full generation is ever
            # materialized on device zero, and no padding enters the optimizer.
            with ThreadPoolExecutor(len(devices)) as pool:
                futures = [pool.submit(evaluate_device, device, i) for i, device in enumerate(devices)]
                for future in futures:
                    future.result()
        elif workers > 1 and independent:
            with ThreadPoolExecutor(workers) as pool:
                evaluate_device(devices[0], 0, pool)
        else:
            evaluate_device(devices[0], 0)
        return individuals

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


def _prepare_starts(configs: List[Dict], individuals: List[LeniaIndividual], device: jax.Device | None):
    """Batch GPU dispatch while retaining each candidate's exact random stream."""
    config = configs[0]
    world = config['world_params']
    starts = config['run_params']['nb_init_search']
    channels = world['nb_channels']
    size = config['render_params']['world_size']
    initialize = leniax_init.register[config['algo']['init_slug']]
    builtins = (leniax_init.random_uniform, leniax_init.perlin, leniax_init.cropped_perlin)
    if (device is not None and device.platform == 'gpu' and starts > 0 and initialize in builtins
            and str(jax.random.key_impl(individuals[0].rng_key)) == 'threefry2x32'
            and all(c['algo']['init_slug'] == config['algo']['init_slug'] and c['world_params']['R'] == world['R']
                    for c in configs)):
        keys = jax.device_put(jnp.stack([ind.rng_key for ind in individuals]), device)
        params = [c['kernels_params'][0]['gf_params'] for c in configs]
        keys, noise = leniax_init.initialize_batch(initialize, keys, starts * channels, size, world['R'], params)
        return keys[-1], noise.reshape(len(configs), starts, channels, *size)

    cells = []
    for cfg, ind in zip(configs, individuals):
        key = ind.rng_key if device is None else jax.device_put(ind.rng_key, device)
        key, initial = _initial_states(cfg, key)
        cells.append(initial)
    return key, jnp.stack(cells)


def get_dynamic_args(
    qd_config: Dict,
    leniax_sols: List[LeniaIndividual],
    fft: leniax_kernels.FFTMode = True,
    *,
    base_kernel: jax.Array | None = None,
) -> Tuple[jax.Array, Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
    """Prepare dynamic arguments for parallel simulations.

    Args:
        qd_config: Leniax QD configuration
        leniax_sols: Candidate Leniax solutions
        fft: Choose full FFT, real FFT, or spatial convolution
        base_kernel: Precomputed filters for candidates that only vary growth or weights

    Returns:
        A 2-tuple representing a JAX PRNG key and a 5-tuple of the batch of simulation parameters of shape
        ``[N_sols, N_init, nb_channels, world_dims...]``
    """
    world_params = qd_config['world_params']
    nb_channels = world_params['nb_channels']
    R = world_params['R']

    render_params = qd_config['render_params']
    world_size = render_params['world_size']

    configs = [ind.get_config() for ind in leniax_sols]
    rng_key, cells = _prepare_starts(configs, leniax_sols, base_kernel.device if base_kernel is not None else None)
    all_Ks = []
    all_gf_params = []
    all_kernels_weight_per_channel = []
    all_Ts = []

    def filters(params):
        # Raw filters may contain NumPy arrays whose equality is not scalar.
        fields = [{k: v for k, v in p.items() if k not in ('gf_params', 'h')} for p in params]
        return jax.tree_util.tree_flatten(fields)

    def matches_base(params):
        leaves, structure = filters(params)
        return structure == base_structure and all(np.array_equal(a, b) for a, b in zip(leaves, base_leaves))

    base_leaves, base_structure = filters(qd_config['kernels_params'])
    for config in configs:
        kernels_params = config['kernels_params']

        if base_kernel is not None and matches_base(kernels_params):
            K = base_kernel
            ordered = sorted(kernels_params, key=lambda p: p['c_in'])
            mapping = leniax_kernels.build_mapping(ordered, nb_channels)
        else:
            K, mapping = leniax_kernels.get_kernels_and_mapping(kernels_params, world_size, nb_channels, R, fft)
        all_Ks.append(K)
        all_gf_params.append([params for channel in mapping.cin_gf_params for params in channel])
        all_kernels_weight_per_channel.append(mapping.kernels_weight_per_channel)
        all_Ts.append(config['world_params']['T'])

    # Upload each small parameter array once for the whole chunk.
    dynamic_args = (
        cells,
        jnp.stack(all_Ks),
        jnp.asarray(all_gf_params, dtype=jnp.float32),
        jnp.asarray(all_kernels_weight_per_channel, dtype=jnp.float32),
        jnp.asarray(all_Ts),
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
        save_all(iteration, archive, fitness_domain, fitness, features, frame=math.ceil(iteration / log_freq))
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
    if bests and jax.default_backend() != 'cpu':
        # Spawned processes would each initialize a fresh accelerator runtime
        # and compete for the same GPU memory. Reuse the selected device.
        for item in enumerate(bests):
            render_found_lenia(item)
    elif bests:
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
            all_cells, _, _, stats_dict = leniax_helpers.init_and_run(
                subkey, config, use_init_cells=True, with_jit=True, fft=config['algo'].get('fft', True), stat_trunc=True
            )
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


def save_metrics(metrics: QDMetrics, save_dir: str, *, plot: bool = True):
    """Save one plot per metric and the numerical history."""
    with open(os.path.join(save_dir, 'metrics.json'), 'w') as file:
        json.dump(metrics, file, indent=2)
    if not plot:
        return
    for name, values in metrics.items():
        fig, ax = plt.subplots()
        ax.plot(values["x"], values["y"])
        ax.set(title=name, xlabel="Generation")
        fig.savefig(os.path.join(save_dir, f"{name}.png"))
        plt.close(fig)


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


def save_all(iteration: int, archive: GridArchive, fitness_domain: Tuple, fitness: List, features: List, *, frame: int | None = None):
    """Keep a single latest archive and plot each sampled population beside its grid."""
    archive.save('final.json')
    if len(archive.shape) != 2 or not archive.qd_config.get('other', {}).get('plot', True):
        return
    # FFmpeg expects contiguous filenames even when checkpoints are sparse.
    prefix = f'{frame or iteration:04d}'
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
    plot = archive.qd_config.get('other', {}).get('plot', True)
    save_metrics(metrics, os.getcwd(), plot=plot)
    if not plot:
        return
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
