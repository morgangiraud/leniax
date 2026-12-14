import os
import psutil
import time
import pickle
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

from ribs.archives import ArchiveBase
from ribs.archives import GridArchive, CVTArchive
from ribs.visualize import grid_archive_heatmap, cvt_archive_heatmap
from ribs.emitters import GaussianEmitter, ImprovementEmitter, OptimizingEmitter, RandomDirectionEmitter
from ribs.optimizers import Optimizer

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


def build_optimizer(config: Dict) -> Optimizer:
    """Share the seeded CMA-ME population and archive between search and benchmarks."""
    seed = config['run_params']['seed']
    grid = config['grid']
    archive = GridArchive(grid['shape'], grid['features_domain'], seed=seed)
    archive.qd_config = config

    algo = config['algo']
    bounds = [algo['sampling_domain'] for _ in config['genotype']]
    initial = jnp.array([low + 0.5 * (high - low) for low, high in bounds])
    emitters = [
        emitter(archive, initial, sigma, batch_size=algo['batch_size'], seed=seed + offset, bounds=bounds)
        for offset, (emitter, sigma) in enumerate([
            (GaussianEmitter, algo['mut_sigma0']),
            (OptimizingEmitter, algo['sigma0']),
            (RandomDirectionEmitter, algo['sigma0']),
            (ImprovementEmitter, algo['sigma0']),
        ], start=1)
    ]
    return Optimizer(archive, emitters)


def run_qd_search(
    rng_key: jax.Array,
    qd_config: Dict,
    optimizer: Optimizer,
    fitness_domain: Tuple[int, int],
    eval_fn: Callable,
    log_freq: int = 1,
    n_workers: int = -1
) -> QDMetrics:
    """Run a Quality-diveristy search

    .. Warning::
        - n_workers == -1 means that your evaluation functions handles parallelism
        - n_workers == 0 means that you want to use a sinple python loop function
        - n_workers > 0 means that you want to use python spawn mechanism

    Args:
        rng_key: jax PRNGKey
        qd_config: QD configuration
        optimizer: pyribs Optimizer
        fitness_domain: a 2-tuple of ints representing the fitness bounds
        eval_fn: The evaluation function
        log_freq: Logging frequency
        n_workers: Number of workers used to eval a set of candidate solutions

    Returns:
        Qd metrics
    """
    DEBUG = False
    if DEBUG is True:
        logging.info('!!!! DEBUGGING MODE !!!!')
        if n_workers >= 0:
            logging.info('!!!! n_workers set to 0 !!!!')
            n_workers == 0

    metrics: QDMetrics = {
        "QD Score": {
            "x": [0],
            "y": [0.0],
        },
        "Max Score": {
            "x": [0],
            "y": [0.0],
        },
        "Archive Size": {
            "x": [0],
            "y": [0],
        },
        "Archive Coverage": {
            "x": [0],
            "y": [0.0],
        },
    }
    logging.info(
        f"{'iter':>6}{'coverage':>30}{'mean':>20}{'std':>20}{'min':>16}{'max':>16}{'QD Score':>20}{'Duration':>20}"
    )

    nb_total_bins = optimizer.archive._bins
    nb_iter = qd_config['algo']['budget'] // (qd_config['algo']['batch_size'] * len(optimizer._emitters))
    for itr in range(1, nb_iter + 1):
        t0 = time.time()
        # Request models from the optimizer.
        sols = optimizer.ask()
        rng_key, *subkeys = jax.random.split(rng_key, 1 + len(sols))
        leniax_sols = [LeniaIndividual(qd_config, subkey, params) for subkey, params in zip(subkeys, sols)]

        # Evaluate the models and record the objectives and BCs.
        results: List
        if n_workers == -1:
            # Beware in this case, we expect the evaluation function to handle a list of solutions
            results = eval_fn(leniax_sols)
        elif n_workers == 0:
            results = list(map(eval_fn, leniax_sols))
        else:
            with get_context("spawn").Pool(processes=n_workers) as pool:
                results = pool.map(eval_fn, leniax_sols)

        # Send the results back to the optimizer.
        fits, bcs, metadata = [], [], []
        for _, ind in enumerate(results):
            fits.append(ind.fitness)
            bcs.append(ind.features)
            metadata.append(ind.get_config())
        optimizer.tell(fits, bcs, metadata)

        # Log statistics
        if itr % log_freq == 0 or itr == nb_iter:
            df = optimizer.archive.as_pandas(include_solutions=False)
            metrics["QD Score"]["x"].append(itr)
            qd_score = (df['objective'] - fitness_domain[0]).sum() / (fitness_domain[1] - fitness_domain[0])
            qd_score /= nb_total_bins
            metrics["QD Score"]["y"].append(qd_score)

            metrics["Max Score"]["x"].append(itr)
            min_score = df["objective"].min()
            max_score = df["objective"].max()
            mean_score = df["objective"].mean()
            std_score = df["objective"].std()
            metrics["Max Score"]["y"].append(max_score)

            metrics["Archive Size"]["x"].append(itr)
            metrics["Archive Size"]["y"].append(len(df))
            metrics["Archive Coverage"]["x"].append(itr)
            coverage = len(df) / nb_total_bins * 100
            metrics["Archive Coverage"]["y"].append(coverage)

            save_all(itr, optimizer, fitness_domain, sols, fits, bcs)

            nb_best = 0
            for idx in optimizer.archive._occupied_indices:
                if optimizer.archive._objective_values[idx] >= fitness_domain[1]:
                    nb_best += 1
            nb_best_str = f"({nb_best}) - "
            logging.info(
                f"{itr:>4}/{nb_iter:<4} {nb_best_str + str(len(df)):>22}/{nb_total_bins:<6}{mean_score:>20.4f}"
                f"{std_score:>20.4f}{min_score:>16.4f}{max_score:>16.4f}{qd_score:>16.4f}"
                f"{time.time() - t0:>20.4f}"
            )

    return metrics


###
# QD Utils
###
def load_qd_grid_and_config(grid_fullpath: str) -> Tuple[ArchiveBase, Dict]:
    """Helper function to load the QD grid and configuration

    Args:
        grid_fullpath: The absolute path the pickled grid.

    Returns:
        A 2-tuple representing the QD grid and configuration.
    """
    with open(grid_fullpath, "rb") as f:
        data = pickle.load(f)
        if isinstance(data, ArchiveBase):
            grid = data
            try:
                qd_config = grid.qd_config
            except Exception:
                # backward compatibility
                qd_config = grid.base_config
        else:
            if 'container' in data:
                grid = data['container']
            elif 'algorithms' in data:
                grid = data['algorithms'][0].container
            else:
                raise ValueError('Unknown data')
            qd_config = grid[0].qd_config

    return grid, qd_config


def render_best(grid: ArchiveBase, fitness_threshold: float):
    """Helper function to render configurations above the threshold

    Args:
        grid: QD grid.
        fitness_threshold: Threshold definie what is among the best fitness values
    """
    qd_config = grid.qd_config
    seed = qd_config['run_params']['seed']
    rng_key = leniax_utils.seed_everything(seed)

    real_bests = []
    for idx in grid._occupied_indices:
        if abs(grid._objective_values[idx]) >= fitness_threshold:
            rng_key, subkey = jax.random.split(rng_key)
            lenia = LeniaIndividual(grid._metadata[idx], subkey, grid._solutions[idx])
            real_bests.append(lenia)

    logging.info(f"Found {len(real_bests)} beast!")

    nb_cpus = psutil.cpu_count(logical=False) - 1
    with get_context("spawn").Pool(processes=nb_cpus) as pool:
        pool.map(render_found_lenia, enumerate(real_bests))
    # for lenia_tuple in enumerate(real_bests):
    #     render_found_lenia(lenia_tuple)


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


def save_ccdf(archive: ArchiveBase, fullpath: str):
    """Saves a CCDF showing the distribution of the archive's objective values.

    .. note::
        CCDF = `Complementary Cumulative Distribution Function
        <https://en.wikipedia.org/wiki/Cumulative_distribution_function#Complementary_cumulative_distribution_function_(tail_distribution)>`_

        The CCDF plotted here is not normalized to the range ``(0,1)``.

        This may help when comparing CCDF's among archives with different amounts of coverage
        (i.e. when one archive has more cells filled).

    Args:
        archive: Archive containing the experiment results.
        fullpath: Absolute path to an image file.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(
        archive.as_pandas(include_solutions=False)["objective"],
        50,  # Number of bins.
        histtype="step",
        density=False,
        cumulative=False
    )  # CCDF rather than CDF.
    ax.set_xlabel("Objective Value")
    ax.set_ylabel("Num. Entries")
    ax.set_title("Distribution of Archive Objective Values")
    fig.savefig(fullpath)
    plt.close(fig)


def save_metrics(metrics: QDMetrics, save_dir: str):
    """Plot and save QD metrics.

    Args:
        metrics: Dictionnary of metrics.
        save_dir: Absolute path of the saving directory.
    """
    # Plots.
    for metric in metrics:
        fig, ax = plt.subplots()
        ax.plot(metrics[metric]["x"], metrics[metric]["y"])
        ax.set_title(metric)
        ax.set_xlabel("Iteration")
        fig.savefig(os.path.join(save_dir, f"{metric}.png"))
        plt.close(fig)

    # JSON file.
    with open(os.path.join(save_dir, 'metrics.json'), "w") as file:
        json.dump(metrics, file, indent=2)


def save_heatmap(archive: ArchiveBase, fitness_domain: Tuple, fullpath: str):
    """Save QD heatmap

    Args:
        archive: Archive containing the experiment results.
        fitness_domain: Bounds of fitness values.
        fullpath: Absolute path of the file.
    """
    if isinstance(archive, GridArchive):
        fig, ax = plt.subplots(figsize=(8, 6))
        grid_archive_heatmap(archive, square=False, vmin=fitness_domain[0], vmax=fitness_domain[1], ax=ax)
    elif isinstance(archive, CVTArchive):
        fig, ax = plt.subplots(figsize=(8, 6))
        cvt_archive_heatmap(archive, vmin=fitness_domain[0], vmax=fitness_domain[1], ax=ax)

    ax.set_title("heatmap")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    plt.tight_layout()
    fig.savefig(fullpath)
    plt.close(fig)


def save_parallel_axes_plot(archive: ArchiveBase, fitness_domain: Tuple, fullpath: str):
    """Save parallel axes plot.

    Args:
        archive: Archive containing the experiment results.
        fitness_domain: Bounds of fitness values.
        fullpath: Absolute path of the file.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    # pyribs 0.4 calls Figure.colorbar without an axis, which modern Matplotlib rejects.
    elites = archive.as_pandas(include_solutions=False).sort_values("objective")
    values = elites.batch_behaviors()
    low, high = archive.lower_bounds, archive.upper_bounds
    normalized = (values - low) / (high - low)
    x = np.arange(archive.behavior_dim)
    segments = np.stack([np.broadcast_to(x, normalized.shape), normalized], axis=-1)
    lines = LineCollection(segments, cmap="magma", alpha=0.8)
    lines.set_array(elites.batch_objectives())
    lines.set_clim(*fitness_domain)
    ax.add_collection(lines)
    ax.set_xticks(x, [f"behavior_{i} [{lo:g}, {hi:g}]" for i, (lo, hi) in enumerate(zip(low, high))])
    ax.set(xlim=(0, max(1, len(x) - 1)), ylim=(0, 1), ylabel="Fraction of behavior range")
    fig.colorbar(lines, ax=ax, orientation="horizontal", label="Fitness")

    plt.tight_layout()
    fig.savefig(fullpath)
    plt.close(fig)


def save_emitter_samples(
    archive: ArchiveBase, fitness_domain: Tuple, sols: List, fits: List, bcs: List, fullpath: str, title: str
):
    """Save emitter sampling points.

    Args:
        archive: Archive containing the experiment results.
        fitness_domain: Bounds of fitness values.
        sols: Solutions parameters.
        fits: Fitness measurements.
        bcs: Behaviours measurements.
        fullpath: Absolute path of the file.
        title: Title of the image.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    bcs_jnp = jnp.array(bcs)

    lower_bounds = archive.lower_bounds
    upper_bounds = archive.upper_bounds
    ax.set_xlim(lower_bounds[0], upper_bounds[0])
    ax.set_ylim(lower_bounds[1], upper_bounds[1])

    t = ax.scatter(bcs_jnp.T[0], bcs_jnp.T[1], c=fits, cmap="magma", vmin=fitness_domain[0], vmax=fitness_domain[1])
    fig.colorbar(t, ax=ax, pad=0.1)

    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    plt.tight_layout()
    fig.savefig(fullpath)
    plt.close(fig)


def save_all(current_iter: int, optimizer, fitness_domain: Tuple, sols: List, fits: List, bcs: List):
    """Helper function to all kind of vizualisation for a QD iteration.

    Args:
        current_iter: Current QD iteration.
        optimizer: Pyribs compatible optimizer.
        fitness_domain: Bounds of fitness values.
        sols: Solutions parameters.
        fits: Fitness measurements.
        bcs: Behaviours measurements.
    """
    save_dir = os.getcwd()
    prefix_fullpath = os.path.join(save_dir, f"{str(current_iter).zfill(4)}-")
    save_ccdf(optimizer.archive, f"{prefix_fullpath}archive_ccdf.png")
    save_heatmap(optimizer.archive, fitness_domain, f"{prefix_fullpath}archive_heatmap.png")

    pos = 0
    for emitter_id, emitter in enumerate(optimizer.emitters):
        end = pos + emitter.batch_size
        save_emitter_samples(
            optimizer.archive,
            fitness_domain,
            sols[pos:end],
            fits[pos:end],
            bcs[pos:end],
            f"{prefix_fullpath}emitter_{emitter_id}.png",
            type(emitter).__name__
        )
        pos = end

    # Save Archive
    with open(f"{prefix_fullpath}final.p", 'wb') as handle:
        pickle.dump(optimizer.archive, handle, protocol=pickle.HIGHEST_PROTOCOL)

    if current_iter - 1 > 0:
        previous_prefix_fullpath = os.path.join(save_dir, f"{str(current_iter-1).zfill(4)}-")
        previous_fullpath = f"{previous_prefix_fullpath}final.p"
        if os.path.isfile(previous_fullpath):
            os.remove(previous_fullpath)


###
# QD Debug
###
def rastrigin(pos: jnp.ndarray, A: float = 10.):
    """Values are expected to be between [0, 1]"""
    assert len(pos.shape) == 3
    assert pos.shape[-1] == 2

    pi2 = 2 * math.pi

    scaled_pos = 8 * pos - 4
    z = jnp.sum(scaled_pos**2 - A * np.cos(pi2 * scaled_pos), axis=-1)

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
