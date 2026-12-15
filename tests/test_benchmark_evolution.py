"""Audit the recovered archive and paired before/after analysis offline."""

import json

import numpy as np
import pytest

from tools import benchmark_evolution as bench


def trial_rows():
    rows = []
    for version in ("before", "after"):
        for algorithm, seed in bench.trials():
            n = seed - 700 + (version == "after")
            ids = " ".join(map(str, range(n)))
            rows.append(dict(algorithm=algorithm, seed=seed, version=version, budget=bench.BUDGET, batch_size=bench.BATCH_SIZE,
                             **dict.fromkeys(bench.METRICS, n), cell_ids=ids, bin_ids=ids))
    return rows


def test_paired_bootstrap_uses_matched_seeds_and_rebuilds_from_csv(tmp_path):
    rows = trial_rows()
    # Each seed has a different baseline but gains exactly one cell.
    results = bench.summarize(rows[::-1])
    cell = next(r for r in results if r["algorithm"] == "map_elites" and r["metric"] == "cells")
    assert (cell["before"], cell["after"], cell["delta"], cell["low"], cell["high"], cell["increases"]) == (3, 4, 1, 1, 1, 5)
    for row in rows:
        target = tmp_path / row["version"] / f"{row['algorithm']}-{row['seed']}"
        target.mkdir(parents=True)
        (target / "audit.json").write_text(json.dumps(row))
    bench.report(tmp_path, tmp_path / "raw")
    bench.report(tmp_path / "raw" / "runs.csv", tmp_path / "rebuilt")
    for path in ("runs.csv", "summary.csv"):
        assert (tmp_path / "raw" / path).read_bytes() == (tmp_path / "rebuilt" / path).read_bytes()


def test_paired_report_rejects_mismatched_runs():
    rows = trial_rows()
    for invalid in (rows[:-1], rows + rows[:1], [dict(rows[0], budget=32)] + rows[1:], [dict(rows[0], cell_ids="")] + rows[1:]):
        with pytest.raises(ValueError):
            bench.summarize(invalid)


def test_replay_only_final_winners_using_original_state(tmp_path):
    def entry(name, growth):
        return dict(id=name, m=growth, s=.015, side=128, archive_bin="9-3", tracks={"standard": {"parents": []}})

    data = dict(individuals=[entry("other", .1), entry("selected", .2)], groups=[entry("group", .4)], archive={"9-3": "selected"})
    (tmp_path / "discovery.json").write_text(json.dumps(data))
    crop = np.full((1, 128, 128), .38678, np.float32)
    np.savez_compressed(tmp_path / "states.npz", selected=crop)
    params, rows = bench.saved_proposals(tmp_path)
    assert len(rows) == 1 and rows[0]["rule"] == 0
    np.testing.assert_array_equal(rows[0]["state"], crop)
    np.testing.assert_array_equal(params, np.array([[.2, .015]], np.float32))


def test_timing_window_excludes_warmup_and_overrun():
    from tools import timed_evolution as timed

    row = dict(window=20., batch_size=16, timed_rules=32, seconds=19.8, next_seconds=20.1, checkpoints=[0., 11., 19.8])
    timed.validate_cut(row)
    timed.validate_cut(dict(row, checkpoints="[0.0, 11.0, 19.8]"))
    for invalid in (dict(row, timed_rules=48), dict(row, next_seconds=20.), dict(row, checkpoints=[0., 21., 19.8])):
        with pytest.raises(ValueError):
            timed.validate_cut(invalid)


def test_timed_archive_audit_and_csv_summary(tmp_path, monkeypatch):
    from tools import timed_evolution as timed

    def audit(root, version, timing, manifest):
        assert manifest == "retained.json"
        return {**dict.fromkeys(bench.METRICS, 2), **timing}

    monkeypatch.setattr(bench, "audit_archive", audit)
    for algo, seed, version in timed.trial_order():
        target = tmp_path / version / f"{algo}-{seed}"
        target.mkdir(parents=True)
        row = dict(algorithm=algo, seed=seed, version=version, window=20., batch_size=16,
                   timed_rules=16, seconds=19.8, next_seconds=21., checkpoints=[0., 19.8])
        (target / "timing.json").write_text(json.dumps(row))
    timed.report(tmp_path, tmp_path / "raw")
    timed.report(tmp_path / "raw" / "timed_runs.csv", tmp_path / "rebuilt")
    for path in ("timed_runs.csv", "timed_summary.csv"):
        assert (tmp_path / "raw" / path).read_bytes() == (tmp_path / "rebuilt" / path).read_bytes()


def test_overrun_cannot_overwrite_a_retained_bin(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from leniax.map_elites import GridSearch
    from tools import timed_evolution as timed

    class Archive:
        def __init__(self):
            self.elites = {}

        def save(self, path):
            path.write_text(json.dumps(self.elites))

    archive = Archive()
    optimizer = SimpleNamespace(archive=archive)
    times = iter([100., 119., 121.])

    def run():
        for value in ("warmup", "retained", "overrun"):
            GridSearch.tell(optimizer, value)

    monkeypatch.setattr(sys, "argv", [])
    monkeypatch.setattr(GridSearch, "tell", lambda self, value: self.archive.elites.update(bin=value))
    monkeypatch.setattr(timed, "perf_counter", lambda: next(times))
    monkeypatch.setattr(timed, "import_module", lambda name: SimpleNamespace(run=run))
    with pytest.raises(SystemExit, match="0"):
        timed.worker(tmp_path, "map_elites", 711, "before")
    assert archive.elites == {"bin": "overrun"}
    assert json.loads((tmp_path / "final.json").read_text()) == {"bin": "retained"}
    timing = json.loads((tmp_path / "timing.json").read_text())
    assert timing["timed_rules"] == 16 and timing["seconds"] == 19
