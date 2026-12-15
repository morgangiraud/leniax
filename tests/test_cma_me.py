"""Rule-level CMA feedback from zero to many independently viable organisms."""

import numpy as np
import pytest

from leniax.cma_me import CmaMe
from leniax.map_elites import Discovery, Feedback, MapElites


def config(seed=1, batch=16, dim=2):
    return {
        'run_params': {'seed': seed},
        'genotype': [{'key': str(i)} for i in range(dim)],
        'grid': {'shape': [16, 16], 'features_domain': [[0, 1], [0, 1]]},
        'algo': {'algorithm': 'cma_me', 'batch_size': batch, 'sampling_domain': [0., 1.],
                 'mut_sigma0': 0.01, 'sigma0': 0.15},
    }


def organism(x, score=1.):
    return Discovery(score, [x / 16, .5], {'id': f'{x}-{score}'})


def test_each_emitter_ranks_unique_rules_once(monkeypatch):
    search = CmaMe(config())
    search.direction = np.array([1., 0.])
    parents = {}
    for name, strategy in search.strategies.items():
        monkeypatch.setattr(strategy, 'adapt', lambda genes, name=name: parents.update({name: genes}))

    proposals = search.ask()
    feedback = search.tell([
        # Gaussian.
        [organism(0, .125), organism(15)], [], [], [],
        # Fitness uses the highest score per viable rule, including rejected ties.
        [organism(1, .125)], [organism(1, .5), organism(2, .75)], [], [organism(15)],
        # Direction considers the strongest accepted projection per rule.
        [organism(4), organism(15)], [organism(3), organism(8)], [], [organism(6)],
        # Improvement uses the number of new bins, then improved bins, then gain.
        [organism(9)], [organism(0, .25)], [organism(10, .25), organism(11, .25)], [organism(0, .5)],
    ])
    assert len(feedback) == len(proposals)
    assert feedback[7] == Feedback(0, 0, 0.)
    assert feedback[8] == Feedback(1, 0, 1.)
    assert feedback[14] == Feedback(2, 0, .5)
    np.testing.assert_array_equal(parents['fitness'], proposals[[7, 5]])
    np.testing.assert_array_equal(parents['direction'], proposals[[9, 11, 8]])
    np.testing.assert_array_equal(parents['improvement'], proposals[[14, 12, 15, 13]])


def test_empty_archive_and_sparse_generations_restart_or_adapt():
    search = CmaMe(config())
    first = search.ask()
    assert search.tell([[] for _ in first]) == [Feedback(0, 0, 0)] * len(first)
    assert not search.archive.elites
    for strategy in search.strategies.values():
        assert strategy.age == 0
        np.testing.assert_array_equal(strategy.mean, search.center)

    proposals = search.ask()
    assert not np.array_equal(first, proposals)
    results = [[] for _ in proposals]
    for index in (5, 9, 13):
        results[index] = [organism(index)]
    search.tell(results)
    assert len(search.archive.elites) == 3
    for strategy, index in zip(search.strategies.values(), (5, 9, 13), strict=True):
        assert strategy.age == 1
        np.testing.assert_array_equal(strategy.mean, proposals[index])

    search.ask()
    search.tell([[] for _ in proposals])
    for strategy in search.strategies.values():
        assert strategy.age == 0
        assert any(np.array_equal(strategy.mean, proposals[i]) for i in (5, 9, 13))


def test_flat_scores_restart_from_the_first_elite():
    search = CmaMe(config(seed=2, batch=8))
    for generation in range(6):
        search.ask()
        search.tell([[Discovery(1., [.5, .5], {'generation': generation})] for _ in range(8)])
    assert len(search.archive.elites) == 1
    winner = search.archive.elites[(8, 8)]
    assert winner.metadata['generation'] == 0
    for strategy in search.strategies.values():
        assert strategy.age == 0
        np.testing.assert_array_equal(strategy.mean, winner.solution)


def test_both_algorithms_use_identical_bin_boundaries():
    cfg = config()
    for optimizer in (MapElites, CmaMe):
        search = optimizer(cfg)
        assert search.archive.get_index([.5 - 5e-7, 1.]) == (7, 15)
        assert search.archive.get_index([.5, 1.]) == (8, 15)


def test_high_dimensional_sampling_is_repeatable_bounded_and_spends_partial_batches():
    cfg = config(seed=12, batch=17, dim=18)
    cfg['algo']['sampling_domain'] = [.45, .55]
    searches = [CmaMe(cfg), CmaMe(cfg)]
    for count in (17, 17, 7, 3, 1):
        a, b = [s.ask(count) for s in searches]
        np.testing.assert_array_equal(a, b)
        assert a.shape == (count, 18)
        assert (a >= .45).all() and (a <= .55).all()
        for search in searches:
            search.tell([[Discovery(float(i), row[:2].tolist(), {})] for i, row in enumerate(a)])


def test_invalid_scores_do_not_partially_update_state():
    search = CmaMe(config())
    samples = search.ask()
    with pytest.raises(RuntimeError):
        search.ask()
    results = [[organism(i)] for i in range(len(samples))]
    with pytest.raises(ValueError, match='one list'):
        search.tell(results[:-1])
    for invalid in (organism(0, np.nan), Discovery(.5, [np.inf, .5], {}), Discovery(1., [0.], {})):
        with pytest.raises(ValueError):
            search.tell(results[:-1] + [[invalid]])
        assert not search.archive.elites
    search.tell(results)
    with pytest.raises(RuntimeError):
        search.tell(results)


def test_invalid_step_size_is_rejected():
    cfg = config()
    cfg['algo']['sigma0'] = 0.
    with pytest.raises(ValueError, match='sigma0'):
        CmaMe(cfg)
