"""The same family, genes and rule IDs must yield the same discoveries across devices."""

import os
from pathlib import Path
import subprocess
import sys

import jax
import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from leniax import discovery, helpers, kernels, organism_search, qd, utils
from leniax.lenia import LeniaIndividual


def _config(suffix=''):
    directory = str(Path(__file__).resolve().parents[1] / 'conf')
    with initialize_config_dir(config_dir=directory, version_base='1.3'):
        return utils.get_container(compose(config_name='config_qd_cmame' + suffix), directory)


@pytest.mark.parametrize('suffix', ['', '_with_T', '_behaviours', '_3c6k', '_v2'])
def test_source_and_isolation_match_configured_physics(suffix):
    config = _config(suffix)
    family = qd._family(config)
    genes = np.linspace(.1, .9, len(config['genotype']))
    params = qd.decode_rules(config, genes[None], family)
    rule = LeniaIndividual(config, None, genes.tolist()).get_config()
    world = rule['world_params']
    shape = [64, 64]
    channels = world['nb_channels']
    state = np.random.default_rng(1).random((1, channels, *shape), dtype=np.float32)
    kernel, mapping = kernels.get_kernels_and_mapping(rule['kernels_params'], shape, channels, world['R'])
    update = helpers.build_update_fn(kernel.shape, mapping, world['get_state_fn_slug'], world['weighted_average'])
    expected = update(None, state, kernel, mapping.get_gf_params(), mapping.get_kernels_weight_per_channel(), 1. / world['T'])[0]
    _, frames = discovery.observe(state[None], params, 1, 1, family=family)
    np.testing.assert_allclose(frames[0, 0], expected, rtol=1e-4, atol=1e-5)
    end, clip = discovery.replay(state, params, 128, family=family)
    assert end.shape == state.shape and clip.shape == (1, 64, *shape)
    np.testing.assert_allclose(clip[:, 0], np.rint(expected.max(axis=1) * 255), atol=1)


def test_validate_devices_and_chunk_limits(tmp_path):
    device, = qd.search_devices('cpu', '1')
    with jax.default_device('cpu'):
        assert qd.search_devices() == (device,)
    for count in (0, -1, True, 'many', len(jax.local_devices(backend='cpu')) + 1):
        with pytest.raises(ValueError, match='local'):
            qd.search_devices('cpu', count)
    for options in ({'chunk_size': 0}, {'workers': -1}, {'devices': ()}, {'devices': (device, device)},
                    {'workers': 1.5}, {'log_freq': False}, {'chunk_size': 'all'}):
        with pytest.raises(ValueError):
            qd.run_qd_search(_config(), tmp_path, **options)


def test_invalid_mutations_skip_simulation_without_renumbering(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    config = _config('_3c6k')
    family = qd._family(config)
    genes = np.full((5, len(config['genotype'])), .5)
    rules = qd.decode_rules(config, genes, family)
    rules[0, 1] = 0  # growth width
    rules[2, -1] = 0  # T
    n = len(family.kernels)
    for i, kernel in enumerate(family.kernels):
        if kernel['c_out'] == 1:
            rules[3, 2*n+i] = 0
    observed = []
    monkeypatch.setattr(qd, 'evaluate_batch', lambda recipe, params, ids, *a, **k: observed.extend(ids))
    with ThreadPoolExecutor(1) as threads:
        qd._evaluate(rules, np.arange(5), 7, family, qd.search_devices('cpu'), threads, None, None, 5)
    assert observed == [1, 4]
    genes[0, 0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        qd.decode_rules(config, genes, family)


def _check_multi_device(backend='cpu'):
    from concurrent.futures import ThreadPoolExecutor
    devices = qd.search_devices(backend, 2)
    ids = np.arange(5)
    rules = np.full((len(ids), 2), [.3689554, .069171744], np.float32)
    assigned = []
    original = organism_search._observe

    def observe(recipe, params, indices, seed, family):
        # Drive the real observation kernel with a short trajectory, then
        # inject one deterministic persistent region for extraction per rule.
        worlds = np.zeros((len(indices), 1, 1, 48, 48), np.float32)
        _, frames = discovery.observe(worlds, params[indices], 32, 16, family=family)
        assigned.append((frames.device.id, tuple(indices)))
        return frames.at[:, :, 0, 0, 0, 0].set(.5)

    def validate(rows, params, batch, **kwargs):
        for r in rows:
            r.update(status='confirmed', terminal_groups=1, archive_bin='1-1')

    with pytest.MonkeyPatch.context() as mp, ThreadPoolExecutor(2) as pool:
        mp.setattr(organism_search, '_observe', observe)
        mp.setattr(organism_search, 'validate', validate)
        found = qd._evaluate(rules, ids, 601, None, devices, pool, None, None, 2)
    assert sorted(assigned) == [(0, (0, 1)), (0, (4,)), (1, (2, 3))]
    assert [r['rule'] for r in found.individuals] == list(ids)
    if backend == 'gpu':
        assert organism_search._observe is original
        with ThreadPoolExecutor(2) as pool:
            single = qd._evaluate(rules, ids, 601, None, devices[:1], pool, None, None, 2)
            both = qd._evaluate(rules, ids, 601, None, devices, pool, None, None, 2)
        assert single.individuals
        np.testing.assert_equal(single.individuals, both.individuals)
        assert single.events == both.events


def test_two_local_devices_with_an_uneven_generation():
    env = dict(os.environ, JAX_PLATFORMS='cpu', XLA_FLAGS='--xla_force_host_platform_device_count=2')
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1])
    subprocess.run([sys.executable, __file__], env=env, check=True, timeout=120)


def test_two_gpus_match_single_gpu_when_available():
    if jax.default_backend() != 'gpu' or jax.local_device_count() < 2:
        pytest.skip('Requires two local GPUs')
    _check_multi_device('gpu')


if __name__ == '__main__':
    _check_multi_device()
