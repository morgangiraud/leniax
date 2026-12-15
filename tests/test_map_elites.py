"""Multi-organism archive insertion, rule credit and parent selection."""

import numpy as np
import pytest

from leniax.map_elites import Discovery, Elite, Feedback, GridArchive, MapElites


@pytest.fixture
def config():
    return {
        "run_params": {"seed": 17},
        "genotype": [{"key": key} for key in ("a", "b", "c")],
        "grid": {"shape": [2, 4], "features_domain": [[-1, 1], [0, 1]]},
        "algo": {"batch_size": 4, "sampling_domain": [0.2, 0.8], "mut_sigma0": 2.0},
    }


@pytest.mark.parametrize("sigma", [0.0, 2.0])
def test_seeded_sampling_uses_only_winning_parents(config, sigma):
    config["algo"]["mut_sigma0"] = sigma
    searches = [MapElites(config), MapElites(config)]
    initial, repeat = [search.ask() for search in searches]
    np.testing.assert_array_equal(initial, repeat)
    assert initial.shape == (4, 3)
    assert np.all((0.2 <= initial) & (initial <= 0.8))

    for search in searches:
        results = [
            [Discovery(.25, [-2, 0], {"id": "a"})],
            [Discovery(.5, [-1, 0], {"id": "b"}), Discovery(.25, [.1, .55], {"id": "c"})],
            [],
            [Discovery(.5, [-.9, .1], {"id": "d"}), Discovery(.75, [1, 2], {"id": "e"})],
        ]
        assert search.tell(results) == [
            Feedback(1, 0, .25), Feedback(1, 1, .5), Feedback(0, 0, 0), Feedback(1, 0, .75),
        ]
        assert search.archive.coverage == 3 / 8
        assert search.archive.elites[(0, 0)] == Elite(initial[1].tolist(), .5, [-1, 0], {"id": "b"})
        assert search.archive.elites[(1, 2)] == Elite(initial[1].tolist(), .25, [.1, .55], {"id": "c"})
        assert search.archive.elites[(1, 3)] == Elite(initial[3].tolist(), .75, [1, 2], {"id": "e"})

    children, repeat = [search.ask(size=16) for search in searches]
    np.testing.assert_array_equal(children, repeat)
    assert children.shape == (16, 3)
    if sigma == 0:
        assert set(map(tuple, children)) == set(map(tuple, initial[[1, 3]]))
    else:
        assert children.min() == 0.2
        assert children.max() == 0.8


def test_credit_only_the_best_individual_per_rule_and_bin(config):
    search = MapElites(config)
    search.ask(size=1)
    assert search.tell([[
        Discovery(.25, [.1, .2], {"id": "weak"}),
        Discovery(.5, [.5, .1], {"id": "best"}),
        Discovery(.5, [.9, .1], {"id": "later"}),
        Discovery(.25, [.1, .75], {"id": "other-bin"}),
    ]]) == [Feedback(2, 0, .75)]
    assert search.archive.elites[(1, 0)].metadata["id"] == "best"

    search.ask(size=2)
    assert search.tell([[
        Discovery(.75, [.1, .2], {"id": "better"}),
        Discovery(1., [.1, .2], {"id": "strongest"}),
        Discovery(.125, [.1, .75], {"id": "rejected"}),
    ], []]) == [Feedback(0, 1, .5), Feedback(0, 0, 0)]
    assert search.archive.elites[(1, 0)].metadata["id"] == "strongest"
    assert search.archive.elites[(1, 3)].metadata["id"] == "other-bin"


def test_no_discoveries_preserves_empty_archive_and_exploration(config):
    search = MapElites(config)
    first = search.ask()
    assert search.tell([[] for _ in first]) == [Feedback(0, 0, 0)] * len(first)
    assert search.archive.coverage == 0
    second = search.ask()
    assert not np.array_equal(first, second)
    assert np.all((.2 <= second) & (second <= .8))


@pytest.mark.parametrize("features", [[0], [0, 0, 0], [np.nan, 0], [0, np.inf]])
def test_invalid_descriptors_do_not_enter_archive(config, features):
    archive = GridArchive(config)
    with pytest.raises(ValueError, match="descriptor"):
        archive.add(Elite([0.5] * 3, 1, features, {}))
    assert not archive.elites


def test_grid_boundaries_and_nonfinite_fitness(config):
    archive = GridArchive(config)
    assert archive.get_index([0, 0.25]) == (1, 1)
    assert archive.get_index([1, 1]) == (1, 3)
    with pytest.raises(ValueError, match="finite"):
        archive.add(Elite([0.5] * 3, np.nan, [0, 0], {}))
    assert not archive.elites
