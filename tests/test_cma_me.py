"""CMA-ME references captured from the original Leniax optimizer at 8c0a19a."""

import numpy as np
import pytest

from leniax import qd
from leniax.cma_me import CmaMe
from leniax.map_elites import Elite, GridArchive, MapElites


def config(seed=1, batch=16, dim=2):
    return {
        'run_params': {'seed': seed},
        'genotype': [{'key': str(i)} for i in range(dim)],
        'grid': {'shape': [16, 16], 'features_domain': [[0, 1], [0, 1]]},
        'algo': {'algorithm': 'cma_me', 'batch_size': batch, 'sampling_domain': [0., 1.],
                 'mut_sigma0': 0.01, 'sigma0': 0.15},
    }


def test_seeded_four_emitter_search_matches_original():
    search = qd.build_optimizer(config())
    assert isinstance(search, CmaMe)
    # First candidate from each emitter, in historical order. Later generations
    # exercise covariance adaptation, rejection sampling and archive selection.
    expected = {
        1: [[0.5018905338179354, 0.49477251558519253], [0.4548997975139273, 0.8723659048270477],
            [0.47089987116902365, 0.5817856269110122], [0.7041282336525816, 0.5937961030847174]],
        2: [[0.3699113545276128, 0.6166891680574965], [0.20466361122006607, 0.8921306871328503],
            [0.5734813981610821, 0.7126382654768172], [0.35779131225643257, 0.509043973902053]],
        6: [[0.4060798261210829, 0.4996017147492017], [0.10697335020208074, 0.7847096979014803],
            [0.7764081780534727, 0.6001748920111605], [0.4732122261971877, 0.7710291920249421]],
    }
    for iteration in range(1, 7):
        samples = search.ask()
        if iteration in expected:
            np.testing.assert_allclose(samples[::4], expected[iteration], rtol=0, atol=1e-12)
        fitness = -np.sum((samples - [0.23, 0.77])**2, axis=1)
        search.tell(fitness, samples, [{}] * len(samples))
    assert len(search.archive.elites) == 61


def test_flat_scores_restart_from_the_first_elite():
    search = CmaMe(config(seed=2, batch=8))
    for generation in range(6):
        samples = search.ask()
        search.tell(np.zeros(8), np.full((8, 2), 0.5), [{'generation': generation}] * 8)
    assert len(search.archive.elites) == 1
    assert search.archive.elites[(8, 8)].metadata['generation'] == 0
    np.testing.assert_allclose(samples[::2], [
        [0.5206517868646185, 0.48990155819898634], [0.783746243180249, 0.41713676956444873],
        [0.49960284551247724, 0.31968569974073413], [0.574728881280875, 0.27189884930113317],
    ], rtol=0, atol=1e-12)


def test_archive_gains_and_boundary_rule_survive_json(tmp_path):
    cfg = config()
    archive = GridArchive(cfg)
    near_edge = [0.5 - 5e-7, 1.0]
    assert archive.get_index(near_edge) == (8, 15)
    for score, expected in [(-4., (2, -4.)), (-4., (0, 0.)), (-6., (0, -2.)), (-1., (1, 3.))]:
        assert archive.add(Elite([0., 0.], score, near_edge, {})) == expected
    archive.save(tmp_path / 'final.json')
    assert GridArchive.load(tmp_path / 'final.json').elites == archive.elites
    cfg['algo']['algorithm'] = 'map_elites'
    other = qd.build_optimizer(cfg)
    assert isinstance(other, MapElites)
    assert other.archive.get_index(near_edge) == (7, 15)


def test_high_dimensional_search_stays_bounded_and_spends_partial_batches():
    cfg = config(seed=12, batch=17, dim=18)
    cfg['algo']['sampling_domain'] = [0.45, 0.55]
    search = CmaMe(cfg)
    for count in (17, 17, 7, 3, 1):
        samples = search.ask(count)
        assert samples.shape == (count, 18)
        assert (samples >= 0.45).all() and (samples <= 0.55).all()
        search.tell(np.arange(count), samples[:, :2], [{}] * count)


def test_invalid_scores_do_not_partially_update_state():
    search = CmaMe(config())
    samples = search.ask()
    with pytest.raises(RuntimeError):
        search.ask()
    with pytest.raises(ValueError):
        search.tell(np.arange(16), samples[:-1], [{}] * 16)
    scores = np.arange(16, dtype=float)
    scores[-1] = np.nan
    with pytest.raises(ValueError):
        search.tell(scores, samples, [{}] * 16)
    assert not search.archive.elites
    search.tell(np.arange(16), samples, [{}] * 16)
    with pytest.raises(RuntimeError):
        search.tell(np.arange(16), samples, [{}] * 16)


def test_unknown_algorithm_or_invalid_step_size_is_rejected():
    cfg = config()
    cfg['algo']['sigma0'] = 0.
    with pytest.raises(ValueError, match='sigma0'):
        qd.build_optimizer(cfg)
    cfg['algo']['algorithm'] = 'unknown'
    with pytest.raises(ValueError, match='algorithm'):
        qd.build_optimizer(cfg)
