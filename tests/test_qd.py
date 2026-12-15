import json
import os
import unittest
import pytest
import numpy as np
from hydra import compose, initialize

from leniax import qd, initializations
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

    def test_prepare_batch(self):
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

        rng_key, dynamic_args = initializations.prepare_batch(leniax_sols, fft=False)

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

        rng_key, dynamic_args = initializations.prepare_batch(leniax_sols, fft=True)
        all_Ks_jnp = dynamic_args[1]
        np.testing.assert_array_equal(all_Ks_jnp.shape, [2, 1, nb_channels, nb_kernels] + world_size)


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
def test_evolution_keeps_many_isolates_but_credits_distinct_starts(tmp_path, monkeypatch, algorithm):
    from pathlib import Path
    from hydra import initialize_config_dir
    from leniax import organism_search
    from leniax.organism_replay import archive_bin

    root = str(Path(__file__).resolve().parents[1] / 'conf')
    with initialize_config_dir(config_dir=root, version_base='1.3'):
        config = leniax_utils.get_container(compose(config_name='config_qd_cmame'), root)
    config['algo'].update(algorithm=algorithm, budget=5, batch_size=2)
    observed = []

    def source(recipe, params, indices, seed, family):
        observed.extend(indices.tolist())
        assert recipe is organism_search.DISCOVERY and family is None
        # Each first start contains two disconnected clones and a second shape.
        frames = np.zeros((2, len(indices), 2, 1, 64, 96), np.float32)
        for i, rule in enumerate(indices):
            if rule in (0, 4):
                frames[:, i, 0, 0, 0, [0, 30]] = .321087
                frames[:, i, 0, 0, 0, 60] = .711002
                if rule == 4:
                    frames[:, i, 1, 0, 0, 0] = .321087
            if rule == 1:
                frames[:, i, 0, 0, 0, 0] = .8  # terminal group only
        return frames

    def validate(rows, params, batch, **options):
        for r in rows:
            r.update(status='confirmed', terminal_groups=2 if r['rule'] == 1 else 1,
                     deformation=0., compactness=float(r['state'].max()), horizon=4096,
                     clip=np.full((64, 128, 128), 42 + r['rule'], np.uint8))
            r['archive_bin'] = archive_bin(r)

    monkeypatch.setattr(organism_search, '_observe', source)
    monkeypatch.setattr(organism_search, 'validate', validate)
    metrics = qd.run_qd_search(config, tmp_path, chunk_size=1, log_freq=5)
    assert observed == list(range(5))
    assert metrics == json.loads((tmp_path / 'metrics.json').read_text())
    assert [g['evaluations'] for g in metrics['generations']] == [2, 4, 5]
    assert [g['archive_bins'] for g in metrics['generations']] == [2, 2, 2]
    assert [g['improved_bins'] for g in metrics['generations']] == [0, 0, 1]
    assert metrics['generations'][-1]['qd_score'] == 3 / 32
    data = json.loads((tmp_path / 'discovery.json').read_text())
    assert len(data['individuals']) == 7 and len(data['groups']) == 1 and len(data['rules']) == 5
    assert set(data['archive'].values()) == {'individuals_2', 'individuals_3'}
    with np.load(tmp_path / 'states.npz') as states, np.load(tmp_path / 'clips.npz') as clips:
        for row in data['individuals'] + data['groups']:
            assert states[row['id']].dtype == np.float32
            assert clips[row['id']].dtype == np.uint8
            assert clips[row['id']].min() == 42 + row['rule']
            assert [row['m'], row['s']] == data['rules'][row['rule']]
        assert states['individuals_3'].max() == np.float32(.321087)
    with pytest.raises(FileExistsError):
        qd.run_qd_search(config, tmp_path)
