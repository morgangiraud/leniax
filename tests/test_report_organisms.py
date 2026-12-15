import csv
import json
import sys

import pytest

from tools import report_organisms as report


def write_run(root, trial, cells, rules=512, **extras):
    data = dict.fromkeys(report.METRICS, 0)
    data.update(trial, rules=rules, cells=cells, seconds=0.5, confirmed=cells + 5, **extras)
    folder = root / trial["id"]
    folder.mkdir()
    (folder / "summary.json").write_text(json.dumps(data))


def test_report_ranks_only_complete_panels(tmp_path, monkeypatch):
    with report.SCREEN.open() as source:
        trials = list(csv.DictReader(source))
    for i, cells in enumerate([6, 8, 10, 3, 7, 8, 70, 82, 105, 88]):
        write_run(tmp_path, trials[i], cells, rules=12 if i == 8 else 512)
    for i in range(30, 33):
        write_run(tmp_path, trials[i], 8)

    out = tmp_path / "report"
    monkeypatch.setattr(sys, "argv", ["report_organisms", str(tmp_path), "--out", str(out)])
    report.main()
    assert (out / "summary.png").read_bytes().startswith(b"\x89PNG")
    with (out / "runs.csv").open() as table:
        runs = list(csv.DictReader(table))
    assert len(runs) == 12 and all(run["rules"] == "512" for run in runs)
    with (out / "summary.csv").open() as table:
        rows = list(csv.DictReader(table))
    assert len(rows) == 40
    assert [rows[i]["rank"] for i in (0, 1, 10)] == ["1", "3", "1"]
    assert [rows[i]["layout_rank"] for i in (0, 1, 10)] == ["1", "2", "1"]
    assert float(rows[0]["mean_seconds"]) == 0.5
    assert float(rows[0]["mean_cells"]) == 8
    assert float(rows[0]["mean_confirmed"]) == 13
    assert rows[2]["cells_501"] == "70" and rows[2]["cells_503"] == "" and rows[2]["rules_503"] == "12"
    assert [r["complete_seeds"] for r in rows[:5]] == ["3", "3", "2", "1", "0"]
    for row in rows[2:5]:
        assert row["status"] == "incomplete"
        assert row["rank"] == row["layout_rank"] == row["mean_cells"] == ""


def test_changed_horizon_excludes_run(tmp_path):
    with report.SCREEN.open() as source:
        trial = next(csv.DictReader(source))
    write_run(tmp_path, {**trial, "confirmation_steps": 128}, 99)
    with pytest.warns(UserWarning, match="confirmation_steps"):
        rows, valid = report.aggregate(tmp_path)
    assert not valid
    assert rows[0]["complete_seeds"] == 0
    assert all(row["rank"] is None for row in rows)


def test_rebuild_from_per_seed_csv(tmp_path, monkeypatch):
    with report.SCREEN.open() as source:
        trials = list(csv.DictReader(source))
    for i, trial in enumerate(trials[:4]):
        write_run(tmp_path, trial, i, spacing_x=32.0, spacing_y=128 / 3, source_seconds=.49)
    write_run(tmp_path, trials[5], 0, extra="timing, notes")
    original, rebuilt = tmp_path / "report", tmp_path / "rebuilt"
    for root, dest in [(tmp_path, original), (original / "runs.csv", rebuilt)]:
        monkeypatch.setattr(sys, "argv", ["report_organisms", str(root), "--out", str(dest)])
        report.main()
    for name in ("runs.csv", "summary.csv", "summary.png"):
        assert (original / name).read_bytes() == (rebuilt / name).read_bytes()
    with (rebuilt / "runs.csv").open() as table:
        runs = list(csv.DictReader(table))
    assert runs[0]["spacing_x"] == "32.0" and float(runs[0]["spacing_y"]) == 128 / 3
    assert runs[0]["source_seconds"] == "0.49" and runs[-1]["extra"] == "timing, notes"
