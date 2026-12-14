import numpy as np
import pytest

from benchmarks import run, search, utilities


def test_case_sizes_inputs_and_burnin(monkeypatch):
    calls = []

    def make_task(name, key, config, size):
        def evaluate():
            calls.append((name, size))
            # Mismatched PRNG inputs between layouts or multipliers are observable.
            result = np.full((size, 2, 3, 4), np.asarray(key)[0])
            return np.moveaxis(result, 1, -1) if name == "potential_clast" else result

        return evaluate

    monkeypatch.setattr(run, "make_run_fn", make_task)
    options = {"tasks": ["potential_cfirst", "potential_clast"], "multipliers": [1, 2], "burnin": 2, "repetitions": 3}
    records = run.run_cases({"bench": options, "run_params": {"seed": 1}})
    assert [(record["task"], record["multiplier"]) for record in records] == [
        (task, size) for size in options["multipliers"] for task in options["tasks"]
    ]
    for record in records:
        assert calls.count((record["task"], record["multiplier"])) == 6  # first, two burn-in, three timed
        assert len(record["warm_seconds"]) == 3


def test_repeated_output_mismatch_is_an_error():
    results = iter([np.zeros(2), np.ones(2)])
    with pytest.raises(AssertionError):
        utilities.measure(lambda: next(results), repetitions=1)


@pytest.mark.parametrize("actual", [np.ones((1, 2)), np.array([1, np.nan])])
def test_consistency_rejects_broadcasts_and_nan(actual):
    with pytest.raises(AssertionError):
        utilities.assert_consistent(np.ones(2), actual)


def test_search_comparison_requires_same_work_and_results():
    baseline = {
        "environment": {"backend": "cpu", "device": "cpu", "logical_cpus": 2},
        "workload": {"seed": 1},
        "timing": {"median_seconds": 6.0},
        "fitness": [3],
        "bins": [[1, 2]],
        "occupied_bins": 1,
        "new_full_length_bins": 1,
        "features": [[0.3, 0.9]],
        "winners": [[0, 2]],
    }
    assert search.compare(baseline, {**baseline, "timing": {"median_seconds": 3.0}}) == 2
    with pytest.raises(ValueError):
        search.compare(baseline, {**baseline, "workload": {"seed": 2}})
    # Untagged reports are from the original CMA-ME benchmark.
    assert search.compare(baseline, {**baseline, "workload": {"seed": 1, "algorithm": "cma_me"}}) == 1
    with pytest.raises(ValueError):
        search.compare(baseline, {**baseline, "workload": {"seed": 1, "algorithm": "map_elites"}})
    for change in ({"fitness": [2]}, {"features": [[0.9, 0.3]]}, {"winners": [[0]]}, {"bins": [[1, 3]]}):
        with pytest.raises(AssertionError):
            search.compare(baseline, {**baseline, **change})


def test_optimizer_samples_each_gene_independently_of_grid_size():
    from pathlib import Path
    import hydra
    from leniax import qd, utils

    folder = str(Path(__file__).resolve().parents[1] / "conf")
    with hydra.initialize_config_dir(config_dir=folder, version_base="1.3"):
        cfg = hydra.compose(config_name="config_qd_cmame")
    config = utils.get_container(cfg, folder)
    config["genotype"].append({"key": "world_params.T", "type": "int", "domain": [2, 20]})
    population = qd.build_optimizer(config).ask()
    assert population.shape == (config["algo"]["batch_size"], 3)
    np.testing.assert_array_equal(population, qd.build_optimizer(config).ask())
