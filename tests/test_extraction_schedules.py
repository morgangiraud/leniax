"""CPU extraction schedules for the matched source-time comparison."""

import subprocess
import sys

import numpy as np
import pytest

from leniax.organism_replay import extract, extract_rule


def test_worker_import_avoids_jax_and_experiment_tools():
    # A fresh interpreter models the process pool's spawn start method.
    worker = """
import sys
from leniax.organism_replay import extract_rule
assert 'jax' not in sys.modules and 'tools' not in sys.modules
"""
    subprocess.run([sys.executable, '-c', worker], check=True)


def test_four_keeps_every_observation_without_inferred_lineage():
    frames = np.zeros((4, 1, 64, 128), np.float32)
    frames[0, 0, 0, [0, 64]] = .456789
    frames[1, 0, 0, 0] = .0625
    frames[2, 0, 32, :] = 1  # Wraps completely and cannot be isolated.
    frames[3, 0, 0, 0] = .456789
    rows, events, info = extract(frames, 11, 3, False, schedule='four')
    assert not events
    assert info == dict(rule=11, start=3, oversize=1, faint=1, transient=0)
    assert [(r['step'], r['x']) for r in rows] == [(64, 0), (64, 64), (128, 0), (512, 0)]
    assert len({r['tracks']['standard']['id'] for r in rows}) == len(rows)
    for row in rows:
        assert (row['rule'], row['start']) == (11, 3)
        assert set(row['tracks']) == {'standard'}
        assert row['tracks']['standard']['parents'] == ()
        assert row['tracks']['standard']['frames'] == 1
        assert row['state'].dtype == np.float32
        assert row['state'].sum() == np.float32(.0625 if row['step'] == 128 else .456789)


def test_early_matches_truncated_tracking_with_split_and_merge():
    frames = np.zeros((32, 1, 64, 128), np.float32)
    for frame, offset in zip(frames[:16], [10, 9, 8, 7, 6, 5, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14], strict=True):
        frame[0, 0, [64 - offset, 64 + offset]] = .75
    frames[16:, 0, 32, 0] = .25
    reference, ref_events, ref_info = extract(frames[:16], 9, 1, False)
    assert {e['kind'] for e in ref_events} == {'merge', 'split', 'collision'}
    assert max(r['step'] for r in reference) == 256
    assert max(r['step'] for r in extract(frames, 9, 1, False, 'track')[0]) == 512
    for source in (frames[:16], frames):
        rows, events, info = extract(source, 9, 1, False, schedule='early')
        assert events == ref_events and info == ref_info
        for actual, expected in zip(rows, reference, strict=True):
            np.testing.assert_equal(actual, expected)


@pytest.mark.parametrize('schedule,length,expected', [('track', 32, [512]), ('early', 32, [256]), ('four', 4, [64, 128, 256, 512])])
def test_extract_rule_selects_rule_and_start_and_forwards_schedule(tmp_path, schedule, length, expected):
    frames = np.zeros((length, 2, 2, 1, 48, 64), np.float32)
    frames[:, 1, 0, 0, 0, 0] = .25
    frames[:, 1, 1, 0, 0, 0] = .75
    path = tmp_path / 'worlds.bin'
    frames.tofile(path)
    results = extract_rule(path, frames.shape, 1, 313, False, schedule)
    assert len(results) == 2
    for start, (rows, events, info) in enumerate(results):
        assert not events and (info['rule'], info['start']) == (313, start)
        assert [r['step'] for r in rows] == expected
        assert all(r['state'].sum() == (.25, .75)[start] for r in rows)


@pytest.mark.parametrize('schedule,dense', [('four', True), ('early', True), ('other', False), ('four', False)])
def test_reject_invalid_schedule_or_input_length(schedule, dense):
    frames = np.zeros((16, 1, 48, 64), np.float32)
    with pytest.raises(ValueError):
        extract(frames, 5, 0, dense, schedule)
