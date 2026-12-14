import json
import os
import unittest
import pytest
import jax.numpy as jnp
import numpy as np
from hydra import compose, initialize

from leniax import qd as leniax_qd
from leniax.lenia import LeniaIndividual
from leniax import utils as leniax_utils

cfd = os.path.dirname(os.path.realpath(__file__))
fixture_dir = os.path.join(cfd, 'fixtures')


class TestQD(unittest.TestCase):
    def test_get_config(self):
        config = {
            'kernels_params': [{
                'r': 1,
                'b': "1",
                'm': 0.17,
                's': 0.015,
                'h': 1,
                'k_id': 0,
                'gf_id': 0,
                'c_in': 0,
                'c_out': 0,
            }],
            'genotype': [{
                'key': 'kernels_params.0.m', 'domain': [0., .5], 'type': 'float'
            }, {
                'key': 'kernels_params.0.s', 'domain': [0., 2.], 'type': 'float'
            }]
        }
        rng_key = leniax_utils.seed_everything(1)
        ind = LeniaIndividual(config, rng_key, [0.7, 0.3])

        new_config = ind.get_config()
        true_config = {
            'kernels_params': [{
                'r': 1, 'b': '1', 'm': 0.35, 's': 0.6, 'h': 1, 'k_id': 0, 'gf_id': 0, 'c_in': 0, 'c_out': 0
            }],
            'genotype': [{
                'key': 'kernels_params.0.m', 'domain': [0.0, 0.5], 'type': 'float'
            }, {
                'key': 'kernels_params.0.s', 'domain': [0.0, 2.0], 'type': 'float'
            }]
        }

        self.assertDictEqual(true_config, new_config)

    def test_get_dynamic_args(self):
        with initialize(config_path='fixtures'):
            omegaConf = compose(config_name="qd_config-test")
            qd_config = leniax_utils.get_container(omegaConf, fixture_dir)

        world_params = qd_config['world_params']
        nb_channels = world_params['nb_channels']
        R = world_params['R']
        nb_kernels = len(qd_config['kernels_params'])
        render_params = qd_config['render_params']
        world_size = render_params['world_size']

        seed = qd_config['run_params']['seed']
        rng_key = leniax_utils.seed_everything(seed)

        leniax_sols = [
            LeniaIndividual(qd_config, rng_key, [0.2, 0.02]), LeniaIndividual(qd_config, rng_key, [0.3, 0.03])
        ]

        rng_key, dynamic_args = leniax_qd.get_dynamic_args(qd_config, leniax_sols, fft=False)

        assert len(dynamic_args) == 5
        all_cells0_jnp = dynamic_args[0]
        all_Ks_jnp = dynamic_args[1]
        all_gf_params_jnp = dynamic_args[2]
        all_kernels_weight_per_channel_jnp = dynamic_args[3]
        all_Ts_jnp = dynamic_args[4]

        np.testing.assert_array_equal(all_cells0_jnp.shape, [2, 3, nb_channels] + world_size)
        np.testing.assert_array_equal(all_Ks_jnp.shape, [2, nb_channels * nb_kernels, 1, R * 2 - 1, R * 2 - 1])
        np.testing.assert_array_equal(all_gf_params_jnp.shape, [2, nb_kernels, 2])
        np.testing.assert_array_equal(all_kernels_weight_per_channel_jnp.shape, [2, 1, nb_kernels])
        np.testing.assert_array_equal(all_Ts_jnp.shape, [2])

        rng_key, dynamic_args = leniax_qd.get_dynamic_args(qd_config, leniax_sols, fft=True)
        all_Ks_jnp = dynamic_args[1]
        np.testing.assert_array_equal(all_Ks_jnp.shape, [2, 1, nb_channels, nb_kernels] + world_size)

    def test_update_individuals(self):
        with initialize(config_path='fixtures'):
            omegaConf = compose(config_name="qd_config-test")
            qd_config = leniax_utils.get_container(omegaConf, fixture_dir)
            del qd_config['phenotype']

        seed = qd_config['run_params']['seed']
        rng_key = leniax_utils.seed_everything(seed)

        inds = [LeniaIndividual(qd_config, rng_key, [0.2, 0.02]), LeniaIndividual(qd_config, rng_key, [0.3, 0.03])]

        stats = {
            'N': jnp.array([[1, 2, 3], [1, 3, 4]]),
        }

        new_inds = leniax_qd.update_individuals(inds, stats)

        assert len(new_inds) == 2
        assert new_inds[0].fitness == 3
        assert new_inds[1].fitness == 4


def test_valid_descriptor_window_and_ties():
    import jax

    config = {'algo': {}, 'phenotype': ['behaviours.mass']}
    inds = [LeniaIndividual(config, jax.random.key(i)) for i in range(3)]
    mass = jnp.full((3, 150, 3), jnp.nan)
    mass = mass.at[0, :2, 1].set(jnp.array([1., 3.]))
    mass = mass.at[1, 2:130, 2].set(4.)
    stats = {'N': jnp.array([[1, 2, 2], [10, 20, 130], [0, 0, 0]]), 'mass': mass}

    leniax_qd.update_individuals(inds, stats, fitness_coef=-2.)
    assert [ind.fitness for ind in inds] == [-4, -260, 0]
    assert [ind.features for ind in inds] == [[2.], [4.], [0.]]
    assert [ind.qd_config['algo']['best_init_idxs'] for ind in inds] == [[1, 2], [2], [0, 1, 2]]


def test_replay_winning_start():
    import jax
    from leniax import helpers

    with initialize(config_path='fixtures', version_base='1.3'):
        config = leniax_utils.get_container(compose(config_name="orbium-test"), fixture_dir)
    config['run_params'].update(nb_init_search=3, max_run_iter=8)
    ind = LeniaIndividual(config, jax.random.PRNGKey(1))
    _, args = leniax_qd.get_dynamic_args(config, [ind])
    leniax_qd.update_individuals([ind], {'N': jnp.array([[1, 2, 8]])})
    winner = ind.get_config()
    _, starts = leniax_qd.replay_initial_states(winner)
    winner['run_params']['init_cells'] = starts[winner['algo']['best_init_idxs'][0]]
    cells, _, _, stats = helpers.init_and_run(ind.rng_key, winner, stat_trunc=True)
    np.testing.assert_array_equal(cells[0, 0], args[0][0, 2])
    assert not np.array_equal(cells[0, 0], args[0][0, 0])
    assert stats['N'] == ind.fitness


def test_partial_gene_update_and_discrete_endpoints():
    config = {
        'kernels_params': [{'gf_params': [0.2, 0.04]}],
        'world_params': {'T': 10, 'kind': 'a'},
        'genotype': [
            {'key': 'kernels_params.0.gf_params.1', 'domain': [0., 1.], 'type': 'float'},
            {'key': 'world_params.T', 'domain': [2, 4], 'type': 'int'},
            {'key': 'world_params.kind', 'domain': ['a', 'b'], 'type': 'choice'},
        ],
    }
    for val, expected in [(0., (2, 'a')), (0.5, (3, 'b')), (1., (4, 'b'))]:
        updated = LeniaIndividual(config, None, [0.3, val, val]).get_config()
        assert updated['kernels_params'][0]['gf_params'] == [0.2, 0.3]
        assert updated['world_params'] == dict(zip(['T', 'kind'], expected))


@pytest.mark.parametrize("algorithm", ["map_elites", "cma_me"])
def test_search_spends_partial_batch_and_replays_saved_winner(tmp_path, monkeypatch, algorithm):
    import jax
    from leniax import helpers

    with initialize(config_path='fixtures', version_base='1.3'):
        config = leniax_utils.get_container(compose(config_name='qd_config-test'), fixture_dir)
    config['algo'].update(algorithm=algorithm, budget=11, batch_size=8)
    config['run_params'].update(max_run_iter=12, nb_init_search=2)
    search = leniax_qd.build_optimizer(config)
    simulate = leniax_qd.build_eval_lenia_config_mem_optimized_fn(config, staged=True, screening_steps=6)
    batches = []

    def evaluate(individuals):
        batches.append(len(individuals))
        return simulate(individuals)

    monkeypatch.chdir(tmp_path)
    metrics = leniax_qd.run_qd_search(jax.random.PRNGKey(3), config, search, (0, 12), evaluate, log_freq=5)
    assert batches == [8, 3]
    archive, saved_config = leniax_qd.load_qd_grid_and_config(str(tmp_path / 'final.json'))
    assert saved_config == config
    leniax_qd.save_search_results(archive, metrics)
    assert {p.name for p in tmp_path.iterdir()} == {'final.json', 'metrics.json', 'config.yaml'}
    assert json.loads((tmp_path / 'metrics.json').read_text()) == metrics
    assert metrics['Archive Size'] == {'x': [0, 2], 'y': [0, len(archive.elites)]}
    assert metrics['Archive Coverage']['y'][-1] == 100 * archive.coverage
    best = max(archive.elites.values(), key=lambda e: e.fitness)
    assert best.fitness == metrics['Max Score']['y'][-1]
    winner = best.metadata
    key, initial = leniax_qd.replay_initial_states(winner)
    winner['run_params']['init_cells'] = initial[winner['algo']['best_init_idxs'][0]]
    cells, _, _, stats = helpers.init_and_run(key, winner, stat_trunc=True)
    assert len(cells) == stats['N'] == best.fitness
    np.testing.assert_allclose(best.features, [stats['mass_density'].mean(), stats['mass_speed'].mean()], rtol=1e-5, atol=1e-6)
