from contextlib import contextmanager
import json
from types import SimpleNamespace

import jax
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


def test_environment_reports_each_selected_device():
    first = SimpleNamespace(platform="gpu", device_kind="test", id=2, memory_stats=lambda: {"peak_bytes_in_use": 123})
    second = SimpleNamespace(platform="gpu", device_kind="test", id=4, memory_stats=lambda: None)
    report = utilities.environment(first, second)
    assert report["device_count"] == 2
    assert report["peak_device_bytes"] == 123
    assert report["devices"] == [
        {"id": 2, "kind": "test", "peak_device_bytes": 123},
        {"id": 4, "kind": "test", "peak_device_bytes": None},
    ]


def test_search_profile_and_cli_cover_both_optimizers(monkeypatch, tmp_path, capsys):
    from leniax.organism_search import Collection

    calls = []

    @contextmanager
    def trace(path):
        calls.append(path)
        yield

    def evaluate(params, ids, seed, family, devices, threads, pool, scratch, chunk_size):
        assert chunk_size == 1 and pool is not None and scratch == tmp_path
        assert devices == (jax.devices("cpu")[0],)
        calls.append(ids.tolist())
        rows = [
            dict(rule=int(i), start=2, step=64, cell='1-2-3-4', archive_bin='6-2', compactness=.42, deformation=.1,
                 state=np.ones((1, 8, 8), np.float32), clip=np.ones((2, 8, 8), np.uint8))
            for i in ids if i != 1
        ]
        return Collection(individuals=rows, proposals=len(rows))

    monkeypatch.setattr(jax.profiler, "trace", trace)
    monkeypatch.setattr(search.qd, "_evaluate", evaluate)
    args = ["benchmarks.search", "--workers", "2", "--chunk-size", "1", "--scratch", str(tmp_path),
            "--repetitions", "1", "--budget", "3", "--batch-size", "2"]
    output = tmp_path / "baseline.json"
    monkeypatch.setattr("sys.argv", args + ["--profile-dir", str(tmp_path), "--output", str(output)])
    search.main()
    reports = json.loads(capsys.readouterr().out)
    assert reports == json.loads(output.read_text())
    assert set(reports) == {"map_elites", "cma_me"}
    expected = []
    for algorithm, report in reports.items():
        # Each measurement starts a new optimizer. Profile after the two timed searches.
        batch = [[0, 1], [2]]
        expected += batch * 2 + [str(tmp_path / algorithm)] + batch
        assert report["workload"]["algorithm"] == algorithm
        assert report["workload"]["recipe"]["shape"] == [128, 128]
        assert report["workload"]["isolation_steps"] == 4096
        assert len(report["timing"]["warm_seconds"]) == 1
        assert report["starts_per_second"] == pytest.approx(32 * report["candidates_per_second"])
        assert report["generations"][-1] == dict(evaluations=3, archive_bins=1, individuals=2, successful_rules=2, qd_score=1 / 32)
        assert report["outcome"]["winners"]["6-2"] == ["individuals_0", 0, 2, 64, "1-2-3-4"]
    assert calls == expected

    monkeypatch.setattr("sys.argv", args + ["--compare", str(output), "--algorithm", "cma_me"])
    search.main()
    comparison = json.loads(capsys.readouterr().out)
    assert list(comparison) == ["cma_me"]
    assert comparison["cma_me"]["speedup"] > 0


@pytest.mark.parametrize("actual", [np.ones((1, 2)), np.array([1, np.nan])])
def test_consistency_rejects_broadcasts_and_nan(actual):
    with pytest.raises(AssertionError):
        utilities.assert_consistent(np.ones(2), actual)


def test_search_comparison_requires_same_work_and_results():
    baseline = {
        "environment": {"backend": "cpu", "device": "cpu", "logical_cpus": 2, "devices": [{"kind": "cpu"}]},
        "workload": {"seed": 1, "algorithm": "map_elites"},
        "timing": {"median_seconds": 6.0},
        "outcome": {"rules_sha256": "abc", "winners": {"3-5": ["individuals_0", 1, 2, 64, "1-2-3-4"]}},
        "generations": [{"archive_bins": 1, "qd_score": .25}],
    }
    assert search.compare(baseline, {**baseline, "timing": {"median_seconds": 3.0}}) == 2
    environment = {**baseline["environment"], "devices": [{"kind": "cpu"}, {"kind": "cpu"}]}
    assert search.compare(baseline, {**baseline, "environment": environment}) == 1
    environment["devices"][1]["kind"] = "other"
    with pytest.raises(ValueError, match="mixed device kinds"):
        search.compare(baseline, {**baseline, "environment": environment})
    for change in ({"seed": 2}, {"algorithm": "cma_me"}):
        with pytest.raises(ValueError, match="settings"):
            search.compare(baseline, {**baseline, "workload": {**baseline["workload"], **change}})
    for change in ({"outcome": {"winners": {}}}, {"generations": [{"archive_bins": 2, "qd_score": .25}]}):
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
