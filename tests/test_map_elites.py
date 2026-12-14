import numpy as np
import pytest

from leniax.map_elites import Elite, GridArchive, MapElites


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
        search.tell([-5, -3, -3, -4], [[-2, 0], [-1, 0], [-0.9, 0.1], [1, 2]], [{"id": i} for i in range(4)])
        assert search.archive.coverage == 2 / 8
        assert search.archive.elites[(0, 0)] == Elite(initial[1].tolist(), -3, [-1, 0], {"id": 1})
        assert search.archive.elites[(1, 3)].metadata == {"id": 3}

    children, repeat = [search.ask(size=16) for search in searches]
    np.testing.assert_array_equal(children, repeat)
    assert children.shape == (16, 3)
    if sigma == 0:
        assert set(map(tuple, children)) == set(map(tuple, initial[[1, 3]]))
    else:
        assert children.min() == 0.2
        assert children.max() == 0.8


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


def test_json_archive_preserves_replay_metadata(config, tmp_path):
    search = MapElites(config)
    search.ask(size=1)
    metadata = {"algo": {"init_rng_key": [13, 17], "best_init_idxs": [0, 2]}}
    search.tell([32], [[0.5, 0.5]], [metadata])
    path = tmp_path / "final.json"
    search.archive.save(path)
    loaded = GridArchive.load(path)
    assert loaded.qd_config == config
    assert loaded.elites == search.archive.elites
    assert loaded.elites[(1, 2)].metadata == metadata


def test_legacy_archive_rejected_before_decoding(tmp_path):
    path = tmp_path / "final.p"
    path.write_bytes(b"\x80\x04")
    with pytest.raises(ValueError, match="pickle"):
        GridArchive.load(path)
