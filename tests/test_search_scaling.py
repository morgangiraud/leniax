"""Search throughput options must preserve every candidate and its seeded starts."""

import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from leniax import core, kernels, qd, runner, utils
from leniax.lenia import LeniaIndividual


def _config(name='config_qd_cmame_with_T', overrides=()):
    directory = str(Path(__file__).resolve().parents[1] / 'conf')
    with initialize_config_dir(config_dir=directory, version_base='1.3'):
        cfg = utils.get_container(compose(config_name=name, overrides=list(overrides)), directory)
    cfg['render_params']['world_size'] = [64, 64]
    # Leave room for at least one pair of frames 32 steps apart.
    cfg['run_params'].update(nb_init_search=3, max_run_iter=64)
    return cfg


def _evaluate(config, genes, **kwargs):
    population = [LeniaIndividual(config, jax.random.PRNGKey(i), g) for i, g in enumerate(genes)]
    evaluate = qd.build_eval_lenia_config_mem_optimized_fn(config, fitness_coef=-1.25, **kwargs)
    assert evaluate([]) == []
    result = evaluate(population)
    assert all(a is b for a, b in zip(result, population, strict=True))
    return [(ind.fitness, ind.get_config()['algo'], ind.features) for ind in result]


def _assert_match(actual, expected):
    for row, reference in zip(actual, expected, strict=True):
        assert row[:2] == reference[:2]  # fitness, initialization keys and all ties
        np.testing.assert_allclose(row[2], reference[2], rtol=1e-5, atol=1e-6)


def test_worker_stops_at_first_failure_and_retains_last_valid_window():
    def update(key, cells, kernel, params, weights, dt):
        return cells + 1, cells, cells

    def stats(cells, field, potential, shift, center, angle):
        index = cells[:, 0, 0, 0]
        # Oscillation prevents monotonicity failure. The mass disappears
        # at frame 150, which must not overwrite a valid descriptor slot.
        mass = jnp.where(index < 150, 1 + index % 2, 0.)
        return dict(mass=mass, channel_mass=mass[:, None], mass_volume=mass, feature=index), shift, center, angle

    simulate = runner.build_run_until_failure(update, stats, 1024, ('feature',))
    for initial, count, mean in [(0., 150, np.mean(np.arange(22, 150))), (149., 1, 149.), (150., 0, 0.)]:
        actual, values = simulate(jnp.full((1, 2, 2), initial), None, None, None, 1.)
        assert int(actual) == count
        np.testing.assert_array_equal(values, [mean])


@pytest.mark.parametrize('name, genes', [
    ('config_qd_cmame_with_T', [[0., 0.65, 0.05], [1., 0.14, 0.15], [0.2, 0.9, 0.03]]),
    ('config_qd_cmame_v2', [[0.2, 0.3], [0.8, 0.1]]),
    ('config_qd_cmame_3c6k', [[0.35, 0.5, 0.3] * 6, [0.4, 0.15, 0.7] * 6]),
])
def test_workers_match_reference_with_partial_chunks(name, genes):
    cfg = _config(name)
    cpu = qd.search_devices('cpu')
    reference = _evaluate(cfg, genes, devices=cpu)
    result = _evaluate(cfg, genes, devices=cpu, workers=3, chunk_size=2)
    _assert_match(result, reference)


def test_custom_random_rule_preserves_full_population_key_when_chunked(monkeypatch):
    cfg = _config(overrides=['archive=legacy'])
    cfg['world_params']['get_state_fn_slug'] = 'noisy'
    monkeypatch.setitem(core.register, 'noisy', lambda key, cells, field, dt: cells + 0.01 * jax.random.uniform(key, cells.shape))
    genes = [[0.2, 0.12, 0.1], [0.3, 0.4, 0.2], [0.4, 0.2, 0.3]]
    ref = _evaluate(cfg, genes, fft='real')
    result = _evaluate(cfg, genes, fft='real', staged=True, screening_steps=8, chunk_size=2)
    _assert_match(result, ref)
    assert all(row[1]['fft'] == 'real' for row in result)


def test_reuse_kernel_only_when_filter_parameters_match():
    cfg = _config()
    cfg['genotype'].append(dict(key='kernels_params.0.k_params.0', type='float', domain=[0.5, 1.0]))
    population = [LeniaIndividual(cfg, jax.random.PRNGKey(1), [0.5, 0.25, 0.3, r]) for r in (1., 0.)]
    base = qd.get_dynamic_args(cfg, population)[1]
    with patch.object(kernels, 'get_kernels_and_mapping', wraps=kernels.get_kernels_and_mapping) as build:
        cached = qd.get_dynamic_args(cfg, population, base_kernel=base[1][0])[1]
        assert build.call_count == 1
    for expected, actual in zip(base, cached):
        np.testing.assert_array_equal(actual, expected)


def test_validate_devices_and_chunk_limits():
    device, = qd.search_devices('cpu', '1')
    with jax.default_device('cpu'):
        assert qd.search_devices() == (device,)
    for count in (0, -1, True, 'many', len(jax.local_devices(backend='cpu')) + 1):
        with pytest.raises(ValueError, match='local'):
            qd.search_devices('cpu', count)
    cfg = _config()
    for options in ({'chunk_size': 0}, {'workers': -1}, {'devices': ()}, {'devices': (device, device)}):
        with pytest.raises(ValueError):
            qd.build_eval_lenia_config_mem_optimized_fn(cfg, **options)


@pytest.mark.parametrize('size, devices, limit, expected', [
    (5, 4, None, [[[0, 1]], [[2]], [[3]], [[4]]]),
    (2, 4, 1, [[[0]], [[1]], [], []]),
    (9, 2, 2, [[[0, 1], [4, 5], [8]], [[2, 3], [6, 7]]]),
])
def test_device_chunks_avoid_idle_devices_and_preserve_fixed_screening_groups(size, devices, limit, expected):
    rows = list(range(size))
    assigned = [[rows[part] for part in qd._device_chunks(size, devices, i, limit)] for i in range(devices)]
    assert assigned == expected


def _check_multi_device(backend='cpu'):
    devices = qd.search_devices(backend, 2)
    cfg = _config()
    genes = [[0.1 * i, 0.14 * i, 0.15] for i in range(5)]
    reference = _evaluate(cfg, genes, devices=devices[:1])
    assigned = []
    prepare = qd.get_dynamic_args

    def record(config, chunk, *args, **kwargs):
        key, inputs = prepare(config, chunk, *args, **kwargs)
        assert all(x.device == key.device for x in inputs)
        assigned.append((key.device.id, len(chunk)))
        return key, inputs

    with patch.object(qd, 'get_dynamic_args', record):
        actual = _evaluate(cfg, genes, devices=devices, chunk_size=2, staged=True, screening_steps=12)
    assert sorted(assigned) == [(0, 1), (0, 2), (1, 2)]
    _assert_match(actual, reference)


def test_two_local_devices_with_an_uneven_generation():
    # The device count is fixed before JAX initializes, so use a fresh process.
    env = dict(os.environ, JAX_PLATFORMS='cpu', XLA_FLAGS='--xla_force_host_platform_device_count=2')
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1])
    subprocess.run([sys.executable, __file__], env=env, check=True, timeout=120)


def test_two_gpus_match_single_gpu_when_available():
    if jax.default_backend() != 'gpu' or jax.local_device_count() < 2:
        pytest.skip('Requires two local GPUs')
    _check_multi_device('gpu')


if __name__ == '__main__':
    _check_multi_device()
