"""Cross-check simulation results against known motions and stopping times."""

import copy
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import DictConfig, OmegaConf

from leniax import helpers, runner, statistics, utils


def _stationary(_key: jax.Array, cells: jax.Array, *_unused: object) -> tuple[jax.Array, jax.Array, jax.Array]:
    return cells, cells, cells


def _move_right(_key: jax.Array, cells: jax.Array, *_unused: object) -> tuple[jax.Array, jax.Array, jax.Array]:
    return jnp.roll(cells, 1, axis=-1), cells, cells


def _stats(T: float = 10) -> Callable:
    return statistics.build_compute_stats_fn({'R': 2, 'T': T}, {'world_size': [8, 8]})


def _impulse() -> jax.Array:
    return jnp.zeros((1, 1, 8, 8)).at[0, 0, 4, 4].set(1.)


@pytest.mark.parametrize('limit, expected', [(1, 1), (32, 32), (256, 128)])
def test_python_and_scan_count_valid_frames(limit: int, expected: int) -> None:
    dummy = jnp.zeros(())
    args = (jax.random.PRNGKey(0), _impulse(), dummy, dummy, dummy, jnp.asarray(10.), limit, 2, _stationary, _stats())
    full = runner.run(*args)
    truncated = runner.run(*args, stat_trunc=True)
    scanned = runner.run_scan(*args)

    assert full[-1]['N'] == truncated[-1]['N'] == scanned[-1]['N'][0] == expected
    for py, short, compiled in zip(full[:3], truncated[:3], scanned[:3]):
        assert len(py) == limit
        np.testing.assert_array_equal(py, compiled)
        np.testing.assert_array_equal(short, compiled[:expected])


@pytest.mark.parametrize('channel_scale, expected', [(0., 0), (0.25, 1)])
def test_invalid_channel_stops_even_when_total_mass_is_valid(channel_scale: float, expected: int) -> None:
    def grow(_key: jax.Array, cells: jax.Array, *_unused: object) -> tuple[jax.Array, jax.Array, jax.Array]:
        return cells.at[:, 1].multiply(4), cells, cells

    cells = jnp.concatenate([_impulse(), channel_scale * _impulse()], axis=1)
    dummy = jnp.zeros(())
    args = (jax.random.PRNGKey(0), cells, dummy, dummy, dummy, jnp.asarray(10.), 3, 2, grow, _stats())
    py = runner.run(*args, stat_trunc=True)
    scanned = runner.run_scan(*args)
    assert py[-1]['N'] == scanned[-1]['N'][0] == expected
    assert py[0].shape == (expected, *cells.shape)


def test_failure_is_irreversible_and_independent_across_starts() -> None:
    mass = jnp.array([[1., 1.], [0., 1.], [1., 1.]])
    mask = statistics.check_heuristics({'mass': mass, 'mass_volume': mass, 'channel_mass': mass[..., None]})
    np.testing.assert_array_equal(mask, [[True, True], [False, True], [False, True]])


def test_each_candidate_uses_its_own_time_step_for_motion_statistics() -> None:
    key = jax.random.PRNGKey(0)
    cells = _impulse()
    rates = jnp.array([2., 20.])
    dummy = jnp.zeros(2)
    batched, _ = runner.run_scan_mem_optimized(
        key, jnp.stack([cells, cells]), dummy, dummy, dummy, rates, 3, 2, _move_right, _stats()
    )

    # At the second frame the impulse has moved one pixel and turned 90 degrees.
    np.testing.assert_allclose(batched['mass_speed'][:, 1, 0], [1., 10.], rtol=1e-5)
    np.testing.assert_allclose(batched['mass_angle_speed'][:, 1, 0], [180., 1800.], rtol=1e-5)
    for i, rate in enumerate(rates):
        args = (key, cells, dummy[i], dummy[i], dummy[i], rate, 3, 2, _move_right)
        py = runner.run(*args, _stats())[-1]
        reference = runner.run_scan(*args, _stats(float(rate)))[-1]
        for stat in ('mass_speed', 'mass_angle_speed'):
            np.testing.assert_allclose(batched[stat][i], reference[stat], atol=1e-5)
            np.testing.assert_allclose(py[stat], reference[stat], atol=1e-5)


def test_legacy_six_argument_statistics_callback() -> None:
    compute = _stats()

    def custom_stats(
        cells: jax.Array,
        field: jax.Array,
        potential: jax.Array,
        shift: jax.Array,
        centroid: jax.Array,
        angle: jax.Array,
    ) -> tuple[dict, jax.Array, jax.Array, jax.Array]:
        return compute(cells, field, potential, shift, centroid, angle)

    dummy = jnp.zeros(())
    args = (jax.random.PRNGKey(0), _impulse(), dummy, dummy, dummy, jnp.asarray(10.), 2, 2, _move_right, custom_stats)
    for run in (runner.run, runner.run_scan):
        np.testing.assert_allclose(run(*args)[-1]['mass_speed'][1], 5., rtol=1e-5)


def test_multiple_configs_match_individual_orbium_runs() -> None:
    fixtures = Path(__file__).parent / 'fixtures'
    raw_config = OmegaConf.load(fixtures / 'orbium-test.yaml')
    assert isinstance(raw_config, DictConfig)
    base = utils.get_container(raw_config, str(fixtures))
    base['run_params']['max_run_iter'] = 8
    configs = [copy.deepcopy(base) for _ in range(2)]
    configs[1]['world_params']['T'] = 20
    key = jax.random.PRNGKey(0)
    batched = helpers.multi_init_and_run(key, base, configs, use_init_cells=True, fft=True)[-1]

    for i, config in enumerate(configs):
        reference = helpers.init_and_run(key, config)[-1]
        for stat in ('N', 'mass_speed', 'mass_angle_speed'):
            np.testing.assert_allclose(batched[stat][i], reference[stat], rtol=1e-4, atol=1e-4)
