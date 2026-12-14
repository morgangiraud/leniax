import json

import numpy as np
import pytest

from leniax.behavior import clip_signals
from leniax.shape import shape_signals


@pytest.mark.parametrize('stride, lag', [(1, 32), (2, 16), (3, 11), (5, 6)])
def test_clip_translation_wraps_and_uses_actual_lag(stride, lag):
    frame = np.zeros((23, 31), dtype=np.uint8)
    frame[1:5, 28:] = 255
    clip = np.stack([np.roll(frame, (-3 * (i // lag), 4 * (i // lag)), axis=(0, 1)) for i in range(2 * lag + 1)])
    signals = clip_signals(clip, stride, R=13, T=10)
    assert signals['motion_confidence'] == pytest.approx(1)
    assert signals['deformation'] == pytest.approx(0, abs=1e-6)
    assert signals['coherent_speed'] == pytest.approx(5 * 10 / (lag * stride * 13))
    assert signals == clip_signals(clip.astype(np.float32) / 255, stride, R=13, T=10)
    json.dumps(signals, allow_nan=False)


def test_stationary_pattern_has_zero_speed_despite_contrast_change():
    frame = np.eye(17, dtype=np.float32)
    frame[0:3, 6:8] = 1
    clip = np.stack([frame, frame * .5 + .25])
    signals = clip_signals(clip, stride=32, R=5, T=2)
    assert signals['coherent_speed'] == 0
    assert signals['motion_confidence'] == pytest.approx(1)
    for name, values in shape_signals(clip, np).items():
        assert signals[name] == pytest.approx(values.mean())


def test_repeated_bands_use_shortest_equally_good_translation():
    frame = np.zeros((16, 16))
    frame[:, ::4] = 1
    clip = np.stack([frame, np.roll(frame, -1, axis=1)])
    signals = clip_signals(clip, stride=32, R=1, T=1)
    assert signals['coherent_speed'] == pytest.approx(1 / 32)


def test_inconsistent_displacement_is_not_reported_as_locomotion():
    # Each pair aligns perfectly on its own, but they require different shifts.
    frame = np.zeros((31, 31))
    frame[5:8, 5:8] = 1
    clip = np.stack([frame, np.roll(frame, 6, axis=0), frame])
    signals = clip_signals(clip, stride=32, R=5, T=2)
    assert signals['coherent_speed'] is None
    assert .45 < signals['motion_confidence'] < .55
    assert signals['deformation'] == pytest.approx(1 - signals['motion_confidence'])


@pytest.mark.parametrize('clip', [np.zeros((20, 8, 8)), np.full((20, 8, 8), .4), np.eye(8)[None]])
def test_no_usable_motion_pair(clip):
    signals = clip_signals(clip, stride=2, R=5, T=2)
    assert signals['coherent_speed'] is signals['motion_confidence'] is signals['deformation'] is None
    json.dumps(signals, allow_nan=False)


def test_batched_motion_uses_winning_start_and_only_its_valid_frames():
    import jax.numpy as jnp
    from leniax.behavior import build_motion_replay

    def advance(key, cells, kernel, params, weights, dt):
        return jnp.roll(cells, 1, axis=-1), None, None

    rng = np.random.default_rng(2)
    image = rng.random((13, 47), dtype=np.float32)
    counts = np.array([[0, 151], [44, 44], [6, 24], [0, 0]])
    # The second row is a tie. Its first start is a blank.
    starts = np.zeros((len(counts), 2, 1, *image.shape), dtype=np.float32)
    starts[:, 1, 0] = image
    rates = np.array([10, 5, 4, 1])
    signals = build_motion_replay(advance, 13)(starts, rates, rates, rates, rates, counts)
    np.testing.assert_allclose(signals['coherent_speed'], [15 * 10 / (32 * 13), -1, -1, -1], rtol=1e-5)
    np.testing.assert_allclose(signals['deformation'], [0, -1, -1, -1], atol=1e-6)


@pytest.mark.parametrize('workers', [1, 2])
def test_search_axes_match_replayed_clips_without_changing_survival(workers):
    import jax
    from pathlib import Path
    from hydra import compose, initialize_config_dir
    from leniax import atlas_replay, qd, utils
    from leniax.lenia import LeniaIndividual
    from leniax.map_elites import Elite

    folder = str(Path(__file__).resolve().parents[1] / 'conf')
    with initialize_config_dir(config_dir=folder, version_base='1.3'):
        cfg = utils.get_container(compose(config_name='config_qd_cmame', overrides=['archive=legacy']), folder)
    cfg['render_params']['world_size'] = [32, 32]
    cfg['run_params'].update(max_run_iter=150, nb_init_search=3)

    def evaluate():
        population = [LeniaIndividual(cfg, jax.random.PRNGKey(42), row) for row in ([.3, .3], [.9, .04])]
        return qd.build_eval_lenia_config_mem_optimized_fn(cfg, staged=True, screening_steps=20, workers=workers)(population)

    original = evaluate()
    cfg['phenotype'] = ['behaviours.coherent_speed', 'behaviours.deformation']
    cfg['grid']['signal_bounds'] = [[-1 / 63, 1], [-1 / 63, 1]]
    measured = evaluate()
    assert [ind.fitness for ind in measured] == [ind.fitness for ind in original]
    assert [ind.get_config()['algo']['best_init_idxs'] for ind in measured] == [ind.get_config()['algo']['best_init_idxs'] for ind in original]
    entries = [Elite(ind.params, ind.fitness, ind.features, ind.get_config()) for ind in measured]
    for elite, clip, _, _, _ in atlas_replay.replay(cfg, entries):
        signals = clip_signals(clip, 2, cfg['world_params']['R'], cfg['world_params']['T'])
        values = [signals['coherent_speed'], signals['deformation']]
        expected = [0 if x is None else min(1, (63 * x + 1) / 64) for x in values]
        np.testing.assert_allclose(elite.features, expected, atol=1e-5)
