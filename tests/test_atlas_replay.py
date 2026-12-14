from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from leniax import helpers, qd, utils
from leniax.atlas_replay import replay
from leniax.lenia import LeniaIndividual
from leniax.map_elites import Elite


def _preset(suffix='', steps=12, overrides=()):
    path = str(Path(__file__).resolve().parents[1] / 'conf')
    with initialize_config_dir(config_dir=path, version_base='1.3'):
        config = utils.get_container(compose(config_name='config_qd_cmame' + suffix, overrides=list(overrides)), path)
    config['render_params']['world_size'] = [32, 32]
    config['run_params'].update(max_run_iter=steps, nb_init_search=3)
    return config


@pytest.mark.parametrize('suffix', ['', '_with_T', '_behaviours', '_3c6k', '_v2'])
def test_sampled_clip_matches_reference_simulation(suffix):
    config = _preset(suffix)
    ind = LeniaIndividual(config, jax.random.PRNGKey(42), [0.3] * len(config['genotype']))
    ind.set_init_props(ind.rng_key, [1, 2])
    ind.qd_config['algo']['fft'] = 'real' if suffix == '_with_T' else True
    meta = ind.get_config()
    reference = deepcopy(meta)
    key, starts = qd.replay_initial_states(reference)
    reference['run_params']['init_cells'] = starts[1]
    cells, _, _, stats = helpers.init_and_run(key, reference, fft=meta['algo']['fft'], stat_trunc=True)
    elite = Elite(ind.params, float(stats['N']), [], meta)

    (winner, clip, first, count, means), = replay(config, [elite], frames=3, stride=3)
    assert winner is elite and count == 12 and first == 5
    assert meta == ind.get_config()
    assert clip.dtype == np.uint8
    expected = np.asarray(cells)[[5, 8, 11], 0].max(axis=1)
    np.testing.assert_array_equal(clip, np.rint(255 * expected).astype(np.uint8))
    assert set(means) == {'mass_density', 'mass_volume', 'mass_speed'}
    for name in means:
        assert means[name] == pytest.approx(float(stats[name].mean()), rel=1e-5, abs=1e-6)


def test_batch_uses_search_descriptor_window_and_detects_lifetime_drift():
    config = _preset(steps=150, overrides=['archive=legacy'])
    config['phenotype'].append('behaviours.mass_volume')
    # One start lasts beyond the 128-step descriptor window, one dies early.
    candidates = [LeniaIndividual(config, jax.random.PRNGKey(42), genes) for genes in ([0.3, 0.3], [0.9, 0.04])]
    qd.build_eval_lenia_config_mem_optimized_fn(config)(candidates)
    elites = [Elite(ind.params, ind.fitness, ind.features, ind.get_config()) for ind in candidates]
    assert elites[0].fitness == 150 and 0 < elites[1].fitness < 128
    results = replay(config, [*elites, replace(elites[0], fitness=2)], frames=12, stride=3, batch_size=2)
    for elite in elites:
        winner, clip, first, count, means = next(results)
        assert winner is elite and count == elite.fitness
        assert len(clip) == min(12, (count + 2) // 3)
        assert first + (len(clip) - 1) * 3 == count - 1
        np.testing.assert_allclose(list(means.values()), elite.features, rtol=1e-5, atol=1e-6)
    _, clip, _, observed, _ = next(results)
    assert len(clip) == 0 and observed == 150
