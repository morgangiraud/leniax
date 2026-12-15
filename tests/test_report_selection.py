import csv
import json
import sys
from dataclasses import asdict

import pytest

from tools import report_selection as report, select_organisms as selection


def write_trial(path, recipe, seed, shard, budget, step_time):
    area = 512 * selection.REFERENCE.sites // recipe.sites
    pairs = [(1, "A"), (2, "A"), (3, "B")] if recipe.extraction == "track" else [(2, "A"), (4, "A"), (3, "C")]
    visits = [(64, i, c, "0-0") for i, c in pairs] + [(64, 2, "A", "0-0")]
    checkpoints = []
    count = 0
    while count < area or len(checkpoints) * step_time < budget:
        count += selection.BATCH
        if count == area + selection.BATCH:
            visits.append((count, 9, "after-area", "0-1"))
        found = selection.Collection(individuals=[dict(rule=i, cell=c, coherent_speed=0., multipart=False) for _, i, c, _ in visits])
        checkpoints.append(selection.stats(found, (len(checkpoints) + 1) * step_time, count))
    data = dict(recipe=asdict(recipe), seed=seed, shard=shard, budget=budget, warm_seconds=1., checkpoints=checkpoints, visits=visits)
    path.write_text(json.dumps(data))


@pytest.fixture
def panel(tmp_path):
    for shard in (0, 1):
        write_trial(tmp_path / f"calibration-{shard}.json", selection.REFERENCE, 600, shard, 0., 1. + shard / 8)
    for phase in report.PHASES:
        for i, (recipe, seed) in enumerate(selection.trial_order(selection.recipes(phase, tmp_path))):
            path = tmp_path / f"{selection.identifier(recipe)}-{seed}.json"
            write_trial(path, recipe, seed, i % 2, 8.5, 1.5 if recipe.extraction == "track" else .75)
    return tmp_path


def test_paired_cuts_and_csv_replay(panel, monkeypatch):
    raw, rebuilt = panel / "raw", panel / "rebuilt"
    for root, out in ((panel, raw), (raw / "runs.csv", rebuilt)):
        monkeypatch.setattr(sys, "argv", ["report_selection", str(root), "--out", str(out)])
        report.main()
    for name in ("runs.csv", "summary.csv", "summary.png"):
        assert (raw / name).read_bytes() == (rebuilt / name).read_bytes()
    with (raw / "calibration.csv").open() as source:
        timings = list(csv.DictReader(source))
    assert [float(row["seconds_512"]) for row in timings] == [8, 9]
    assert sum(name.startswith("seconds_") for name in timings[0]) == 8
    runs = report.read_runs(raw / "runs.csv")
    assert len(runs) == 80 and len(report.summarize(runs)) == 16
    assert {row["budget"] for row in runs} == {8.5}
    assert runs[0]["timed_seconds"] == 7.5 and runs[0]["timed_evaluations"] == 320
    assert {row["area_evaluations"] for row in runs} == {512, 1024, 2048}
    for row in runs:
        if row["phase"] == "extraction":
            assert row["timed_cells"] == 3 and row["area_cells"] == 2
            assert row["missed_cells"] == row["gained_cells"] == 1
            assert row["missed_pairs"] == row["gained_pairs"] == 2
        else:
            assert row["missed_cells"] is None
    with pytest.raises(ValueError, match="Incomplete seeds"):
        report.summarize(runs[:-1])


@pytest.mark.parametrize("key,value", [("seed", 999), ("budget", 7), ("visits", []), ("checkpoints", [])])
def test_invalid_trial_stops_report(panel, key, value):
    path = panel / f"{selection.identifier(selection.REFERENCE)}-601.json"
    data = json.loads(path.read_text())
    data[key] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        report.collect(panel, 2)
