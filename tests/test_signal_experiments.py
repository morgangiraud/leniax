"""Checks on descriptor calibration and common-grid scoring."""

from pathlib import Path

import jax
import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from leniax import qd, utils
from leniax.map_elites import Elite, GridArchive
from tools.score_signals import _candidate_keys, _cutoff_winners, evaluation_cell


def _config(suffix='', *overrides):
    path = str(Path(__file__).resolve().parents[1] / 'conf')
    with initialize_config_dir(config_dir=path, version_base='1.3'):
        cfg = compose(config_name='config_qd_cmame' + suffix, overrides=list(overrides))
        return utils.get_container(cfg, path)


@pytest.mark.parametrize('suffix', ['', '_with_T', '_behaviours', '_3c6k', '_v2'])
def test_discovery_defaults_keep_missing_motion_separate_from_stationary(suffix):
    cfg = _config(suffix)
    assert cfg['phenotype'] == ['behaviours.compactness', 'behaviours.deformation']
    assert cfg['grid']['signal_bounds'][0] == [0., 1.05]
    for algorithm in ('map_elites', 'cma_me'):
        cfg['algo']['algorithm'] = algorithm
        grid = GridArchive(cfg)
        for raw, expected in [(-1., 0), (0., 1), (1., grid.shape[1] - 1)]:
            cfg['behaviours'] = {'compactness': .525, 'deformation': raw}
            assert grid.get_index(qd._archive_features(cfg)) == (grid.shape[0] // 2, expected)


def test_archive_modes_and_overrides_resolve_before_calibration():
    cfg = _config('', 'archive=coverage')
    assert cfg['phenotype'] == ['behaviours.mass_density', 'behaviours.mass_volume']
    assert cfg['grid']['signal_bounds'] == [[0., 1.], [0., 10.]]
    cfg = _config('', 'archive=locomotion', 'grid.shape=[16,64]')
    assert cfg['phenotype'] == ['behaviours.compactness', 'behaviours.coherent_speed']
    assert cfg['grid']['signal_bounds'] == [[0., 1.05], [-1 / 63, 1.]]
    assert 'signal_bounds' not in _config('', 'archive=legacy')['grid']
    custom = _config('', 'phenotype=[behaviours.mass_density,behaviours.mass_volume]',
                     'grid.features_domain=[[0.25,1],[0,10]]')
    assert 'signal_bounds' not in custom['grid']
    with pytest.raises(ValueError, match='at least two bins'):
        _config('', 'grid.shape=[16,1]')


def test_motion_unavailable_and_stationary_have_distinct_bins():
    config = _config('', 'phenotype=[behaviours.coherent_speed,behaviours.mass_volume]', 'grid.shape=[64,64]')
    config['behaviours'] = {'coherent_speed': -1., 'mass_volume': 5.}
    grid = GridArchive(config)
    assert grid.get_index(qd._archive_features(config)) == (0, 32)
    config['behaviours']['coherent_speed'] = 0.
    assert grid.get_index(qd._archive_features(config)) == (1, 32)
    config['behaviours']['mass_volume'] = np.inf
    with pytest.raises(ValueError, match='nonfinite'):
        qd._archive_features(config)
    config['grid']['features_domain'][1][1] = 10.
    with pytest.raises(ValueError, match='grid domain'):
        qd._archive_features(config)


@pytest.mark.parametrize('budget, batch', [(64, 4), (10, 8), (4, 8)])
def test_discovery_cutoff_matches_candidate_keys(budget, batch):
    cfg = {'algo': {'batch_size': batch, 'budget': budget}, 'run_params': {'seed': 1}}
    key = utils.seed_everything(1)
    keys = []
    for i in range(0, budget, batch):
        key, *candidates = jax.random.split(key, 1 + min(batch, budget - i))
        keys.extend(tuple(k.tolist()) for k in candidates)
    np.testing.assert_array_equal(_candidate_keys(cfg), keys)


def test_cutoff_only_counts_survivors_already_present():
    cfg = {'algo': {'batch_size': 4, 'budget': 12}, 'run_params': {'seed': 1, 'max_run_iter': 128},
           'grid': {'features_domain': [[0., 1.]], 'shape': [4]}}
    keys = _candidate_keys(cfg)
    grid = GridArchive(cfg)
    for i, feature, fitness in [(0, .1, 10), (1, .5, 128), (4, .1, 128), (5, .5, 128), (7, .9, 40)]:
        grid.add(Elite([i], fitness, [feature], {'algo': {'init_rng_key': keys[i].tolist()}}))
    assert [e.solution for e in _cutoff_winners(grid, 4)] == [[1]]
    assert [e.solution for e in _cutoff_winners(grid, 8)] == [[4], [1]]
    with pytest.raises(ValueError, match='does not prove'):
        _cutoff_winners(grid, 9)


def test_evaluation_cell_is_invariant_to_world_seam():
    clip = np.zeros((64, 32, 32), dtype=np.uint8)
    clip[:, :5, :5] = 255
    clip[:, 15:20, 15:20] = 255
    cell, multipart = evaluation_cell(clip, 4)
    assert multipart
    assert evaluation_cell(np.roll(clip, (-3, -2), axis=(1, 2)), 4) == (cell, True)
