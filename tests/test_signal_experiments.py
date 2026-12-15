"""Checks on descriptor calibration and common-grid scoring."""

from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from leniax import qd, utils
from leniax.map_elites import GridArchive
from leniax.evaluation import evaluation_cell
from leniax.organism_replay import archive_features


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
        for raw, expected in [(None, 0), (0., 1), (1., grid.shape[1] - 1)]:
            features = archive_features(dict(compactness=.525, deformation=raw))
            assert grid.get_index(features) == (grid.shape[0] // 2, expected)


def test_reject_unvalidated_archive_and_world_size():
    with pytest.raises(ValueError, match='compactness'):
        qd._family(_config('', 'grid.shape=[32,32]'))
    with pytest.raises(ValueError, match='32 starts'):
        qd._family(_config('', 'render_params.size_power2=8'))
    with pytest.raises(ValueError, match='radius'):
        qd._family(_config('', 'kernels_params.0.k_params.0=2'))
    with pytest.raises(ValueError, match='compactness'):
        qd._family(_config('', 'grid.signal_bounds=[[0,1],[0,1]]'))


@pytest.mark.parametrize('override', ['world_params.nb_channels=2', 'kernels_params.0.c_in=-1', 'kernels_params.0.c_out=1'])
def test_reject_invalid_channel_routing(override):
    with pytest.raises(ValueError, match='channel'):
        qd._family(_config('', override))


def test_weighted_channels_require_incoming_filters():
    config = _config('_3c6k')
    for kernel in config['kernels_params']:
        kernel['c_out'] = 0
    with pytest.raises(ValueError, match='channel'):
        qd._family(config)
    config['world_params']['weighted_average'] = False
    assert not qd._family(config).weighted


def test_evaluation_cell_is_invariant_to_world_seam():
    clip = np.zeros((64, 32, 32), dtype=np.uint8)
    clip[:, :5, :5] = 255
    clip[:, 15:20, 15:20] = 255
    cell, multipart = evaluation_cell(clip, 4)
    assert multipart
    assert evaluation_cell(np.roll(clip, (-3, -2), axis=(1, 2)), 4) == (cell, True)
