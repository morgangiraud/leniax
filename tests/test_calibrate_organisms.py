"""Fast checks on the fixed controls. Long isolated replay lives in the calibration command."""

from collections import Counter

import numpy as np
import pytest

from tools import calibrate_organisms as calibration


@pytest.fixture(scope="module")
def controls():
    with np.load(calibration.REFERENCE / "controls.npz") as data:
        return dict(data)


def test_sources_are_stratified_by_rule(controls):
    rows = calibration.read_csv(calibration.REFERENCE / "sources.csv")
    counts = Counter((r["split"], r["category"]) for r in rows)
    assert counts == {(panel, cls): 8 for panel in ("tuning", "evaluation") for cls in calibration.CLASSES}
    rules = {(r["split"], p.tobytes()) for r, p in zip(rows, calibration.parameters(rows))}
    assert len({key for _, key in rules}) == len(rules)
    assert controls["states"].shape == (64, 128, 128)
    assert controls["clips"].shape == (64, 32, 128, 128)
    assert controls["states"].dtype == controls["clips"].dtype == np.float32
    assert len({frame.tobytes() for frame in controls["states"]}) == 64


def test_seams_cross_live_pixels_at_step_256(controls):
    for clip in controls["clips"]:
        for name in ("horizontal", "vertical", "corner"):
            frame, _ = list(calibration.scene(clip, name))[15]
            if name != "vertical":
                assert frame[0].any() and frame[-1].any()
            if name != "horizontal":
                assert frame[:, 0].any() and frame[:, -1].any()
            if name == "corner":
                assert frame[0, 0] and frame[0, -1] and frame[-1, 0]


def test_copy_labels_remain_distinct_across_seams():
    seed = np.zeros((128, 128), np.float32)
    seed[10:14, 126:128] = 0.89345
    seed[12, 0] = 2e-6
    clip = np.stack([np.roll(seed, i * 9, axis=1) for i in range(32)])
    frames = list(calibration.scene(clip, "pair"))
    for first, second in zip(frames, frames[1:]):
        np.testing.assert_array_equal(np.roll(first[1], 9, axis=1), second[1])
    score, selected = calibration.score_scene(clip, "pair", "euclidean", 0.1)
    assert score == dict(planted=2, step256=2, snapshots=2, proposals=2, split=0, merge=0, switched=0)
    assert len(selected) == 2
    for _, crop in selected.values():
        np.testing.assert_array_equal(np.sort(crop[crop > 0]), np.sort(seed[seed > 0]))
    with pytest.raises(ValueError, match="separated"):
        list(calibration.scene(np.ones_like(clip), "pair"))


def test_temporary_and_persistent_fragmentation(controls):
    for index, expected in [(18, 1), (53, 0)]:
        score, _ = calibration.score_scene(controls["clips"][index], "center", "euclidean", 1e-7)
        assert score["split"] == 1 and score["merge"] == 0
        assert score["step256"] == 0
        assert score["snapshots"] == score["proposals"] == expected


def test_blind_labels_include_vanishing_and_surviving_collisions(controls):
    labels = calibration.read_csv(calibration.REFERENCE / "labels.csv")
    assert Counter(row["outcome"] for row in labels) == dict(separate=10, ambiguous=7, vanish=3, together=4)
    for row, clip in zip(labels, controls["contacts"], strict=True):
        if row["outcome"] == "ambiguous":
            continue
        tracker, count = calibration.interaction(clip, "euclidean", 1e-7)
        events = [event.kind for event in tracker.events]
        assert count == int(row["groups_at_128"])
        assert events == (["merge", "split", "collision"] if row["outcome"] == "separate" else ["merge"])


def test_stress_cases_include_real_groups_larger_than_pilot_crops():
    cases = list(calibration.stress_cases(calibration.REFERENCE))
    assert [name for name, _, _ in cases[:3]] == ["empty", "decay", "growth"]
    assert sorted(state.shape for _, state, _ in cases[3:]) == [(256, 256), (512, 512), (512, 512)]


def test_gates_count_patterns_once_and_skip_ambiguous_contacts():
    base = dict(metric="euclidean", threshold=1e-7)
    summary = [dict(**base, category="all", panel="evaluation", patterns=32, complete=31, split=2, merge=0)]
    predictions = [dict(**base, match=x) for x in (1, 1, "", 0)]
    gates = {row["measure"]: row for row in calibration.gates(summary, predictions)}
    assert gates["recovered_all_placements"]["total"] == 32
    assert gates["recovered_all_placements"]["passed"]
    assert not gates["apparent_split"]["passed"]
    assert gates["distant_merge"]["passed"]
    assert gates["contact_agreement"]["total"] == 3
    assert not gates["contact_agreement"]["passed"]


def test_replay_diagnostics_do_not_relabel_frozen_controls(tmp_path, monkeypatch, capsys):
    controls = np.zeros((2, 128, 128), np.float32)
    crops = {(0, 64): controls[0], (1, 80): controls[1]}
    checks = iter(([[1, 1], [1, 0]], [[1, 1], [1, 1]], [[0, 0], [1, 1]]))
    monkeypatch.setattr(calibration, "validate", lambda states, params: np.asarray(next(checks), dtype=bool))
    assert not calibration.confirm(crops, controls, np.zeros((2, 2)), tmp_path)
    assert calibration.read_csv(tmp_path / "persistence.csv")[1]["live4096"] == "0"
    assert calibration.read_csv(tmp_path / "proposals.csv")[0]["live1024"] == "0"
    output = capsys.readouterr().out
    assert "Replay failures [1]" in output
    assert "Replay failures [(0, 64)]" in output
