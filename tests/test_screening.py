"""Check search work selection independently of numerical differences between JAX devices."""

from pathlib import Path

import hydra
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from leniax import core, qd, runner, utils
from leniax.lenia import LeniaIndividual


@pytest.mark.parametrize('survivors, replay_shape', [(0, None), (1, (1, 1)), (3, (4, 1)), (6, (3, 4)), (12, (3, 4))])
def test_screening_preserves_every_start_and_replays_bounded_shapes(survivors, replay_shape):
    # Each start encodes its own lifetime. Scramble them to check both index axes.
    lifetime = np.arange(12).reshape(4, 3).T
    candidate = np.arange(3)
    calls = []

    def simulate(batch, length):
        cells, parameters = batch
        calls.append((cells.shape, length))
        np.testing.assert_array_equal(cells % 3, np.broadcast_to(parameters[:, None], cells.shape))
        counts = np.minimum(cells, length)
        return {'N': counts, 'feature': counts + 100 * cells}

    cutoff = 12 - survivors
    if not cutoff:
        lifetime = lifetime + 3
        cutoff = 1
    scores = qd._screen_and_replay(simulate, (lifetime, candidate), 20, cutoff)
    np.testing.assert_array_equal(scores['N'], lifetime)
    np.testing.assert_array_equal(scores['feature'], 101 * lifetime)
    expected_calls = [((3, 4), cutoff)]
    if replay_shape:
        expected_calls.append((replay_shape, 20))
    assert calls == expected_calls


def test_multichannel_descriptor_window_matches_valid_sample_mean():
    counts = jnp.array([[0., 2., 130.]])  # Legacy float counts must still index valid frames.
    values = jnp.arange(3 * 135 * 2, dtype=jnp.float32).reshape(1, 135, 3, 2)
    means = qd._window_means(counts, {'channel_mass': values})
    expected = [0., values[0, :2, 1].mean(), values[0, 2:130, 2].mean()]
    np.testing.assert_allclose(means['channel_mass'][0], expected)


def test_custom_update_and_short_runs_use_one_full_pass(monkeypatch):
    path = str(Path(__file__).resolve().parents[1] / 'tests' / 'fixtures')
    with hydra.initialize_config_dir(config_dir=path, version_base='1.3'):
        config = utils.get_container(hydra.compose(config_name='orbium-test'), path)
    config['run_params'].update(max_run_iter=8, nb_init_search=2)
    with pytest.raises(ValueError, match='positive'):
        qd.build_eval_lenia_config_mem_optimized_fn(config, staged=True, screening_steps=0)

    calls = []

    def record(key, cells, kernel, params, weights, T, length, R, update, compute_stats):
        calls.append(length)
        return {'N': jnp.full(cells.shape[:2], length)}, None

    monkeypatch.setattr(runner, 'run_scan_mem_optimized', record)
    monkeypatch.setitem(core.register, 'custom', lambda key, cells, field, dt: cells + jax.random.normal(key, cells.shape))
    for slug, cutoff in [('custom', 2), ('v1', 8), ('v1', 12)]:
        config['world_params']['get_state_fn_slug'] = slug
        evaluate = qd.build_eval_lenia_config_mem_optimized_fn(config, staged=True, screening_steps=cutoff)
        assert evaluate([]) == []
        individual, = evaluate([LeniaIndividual(config, jax.random.PRNGKey(1))])
        assert individual.qd_config['algo']['best_init_idxs'] == [0, 1]
    assert calls == [8, 8, 8]
