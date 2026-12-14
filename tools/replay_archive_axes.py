"""CPU checks for the two single-kernel base archives in experiment 021."""

from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np

from leniax import atlas_replay, helpers, kernels, qd, runner, statistics
from leniax.lenia import LeniaIndividual
from leniax.map_elites import GridArchive
from leniax.shape import shape_signals


def _simulators(cfg):
    world, render = cfg['world_params'], cfg['render_params']
    kernel, mapping = kernels.get_kernels_and_mapping(cfg['kernels_params'], render['world_size'], 1, world['R'], True)
    update = helpers.build_update_fn(kernel.shape, mapping, 'v1', True, True)
    compute = statistics.build_compute_stats_fn(world, render)

    def with_shape(*args, dt):
        stats, *rest = compute(*args, dt=dt)
        stats['compactness'] = shape_signals(args[0][:, 0], jnp)['compactness']
        return stats, *rest

    @jax.jit
    def replay(cells, filters, params, weights, T):
        initial = runner._get_init_carry(cells[None], filters, params, weights, T)

        def step(carry, _):
            old = carry['fn_params'][0]
            carry, frame = runner._scan_fn(carry, None, update, with_shape)
            new = carry['fn_params'][0]
            frame['stats']['turnover'] = jnp.array([jnp.abs(old - new).sum() / (old.sum() + new.sum() + 1e-8)])
            return carry, frame['stats']

        _, stats = jax.lax.scan(step, initial, None, length=1280)
        count = statistics.check_heuristics(stats).sum()
        return count, {k: v[768:1024, 0].reshape(-1) for k, v in stats.items()}

    names = ('mass_density', 'mass_volume', 'mass_speed', 'mass', 'inertia', 'growth_density', 'mass_growth_dist', 'compactness')
    return kernel, replay, runner.build_run_until_failure(update, with_shape, 1024, names), names


def replay_checks(paths, workers=32):
    """Separately test temporal stability of winners and regeneration from new starts."""
    if jax.default_backend() != 'cpu':
        raise ValueError('Set JAX_PLATFORMS=cpu for these checks')
    grids = [GridArchive.load(path / 'final.json') for path in paths]
    cfg = grids[0].qd_config
    for grid in grids:
        c = grid.qd_config
        if (any(c[k] != cfg[k] for k in ('world_params', 'kernels_params', 'render_params', 'genotype'))
                or len(c['kernels_params']) != 1 or c['world_params']['get_state_fn_slug'] != 'v1'
                or not c['world_params']['weighted_average'] or c['algo']['init_slug'] != 'perlin'
                or c['run_params']['nb_init_search'] != 32 or c['run_params']['max_run_iter'] != 1024
                or c['algo'].get('fft', True) is not True):
            raise ValueError('Expected matching base v1 full FFT searches with 32 Perlin starts')
    kernel, replay, simulate, names = _simulators(cfg)
    rules, windows = {}, []
    with ThreadPoolExecutor(workers) as pool:
        for grid in grids:
            elites = [e for e in grid.elites.values() if e.fitness == 1024]
            for e in elites:
                rules.setdefault(tuple(e.metadata['kernels_params'][0]['gf_params']), e.solution)
            results = []
            for start in range(0, len(elites), 64):
                args = atlas_replay._winning_inputs(grid.qd_config, elites[start:start + 64], True, kernel)
                results.extend(pool.map(lambda row: jax.device_get(replay(*row)), zip(*jax.device_get(args))))
            counts = np.array([n for n, _ in results])
            print(f'CPU replay of {len(elites)} winners | >=1024 {sum(counts >= 1024)} | >=1280 {sum(counts >= 1280)}')
            kept = [stats for n, stats in results if n >= 1024]
            windows.append([{k: np.stack([s[k][t:t + 128] for s in kept]).mean(1) for k in kept[0]} for t in (0, 128)])

        keys = jax.random.split(jax.random.PRNGKey(42), len(rules))
        inds = [LeniaIndividual(cfg, key, genes) for key, genes in zip(keys, rules.values())]
        if any(tuple(ind.get_config()['kernels_params'][0]['gf_params']) != rule for ind, rule in zip(inds, rules)):
            raise ValueError('The saved genes did not recreate the archived rules')
        batches = []
        for start in range(0, len(inds), 64):
            _, inputs = qd.get_dynamic_args(cfg, inds[start:start + 64], True, base_kernel=kernel)
            batches.append(qd._cpu_scores(pool, simulate, inputs, names))
    return windows, {k: np.vstack([batch[k] for batch in batches]) for k in batches[0]}
