import json

import numpy as np
import pytest

from leniax.behavior import clip_signals
from leniax.shape import shape_signals


@pytest.mark.parametrize('stride, lag', [(1, 32), (2, 16), (3, 11), (5, 6)])
def test_clip_translation_wraps_and_uses_actual_lag(stride, lag):
    frame = np.zeros((23, 31), dtype=np.uint8)
    frame[1:5, 28:] = 255
    clip = np.stack([np.roll(frame, (-3 * (i // lag), 4 * (i // lag)), axis=(0, 1)) for i in range(2 * lag + 1)])
    signals = clip_signals(clip, stride, R=13, T=10)
    assert signals['motion_confidence'] == pytest.approx(1)
    assert signals['deformation'] == pytest.approx(0, abs=1e-6)
    assert signals['coherent_speed'] == pytest.approx(5 * 10 / (lag * stride * 13))
    assert signals == clip_signals(clip.astype(np.float32) / 255, stride, R=13, T=10)
    json.dumps(signals, allow_nan=False)


def test_stationary_pattern_has_zero_speed_despite_contrast_change():
    frame = np.eye(17, dtype=np.float32)
    frame[0:3, 6:8] = 1
    clip = np.stack([frame, frame * .5 + .25])
    signals = clip_signals(clip, stride=32, R=5, T=2)
    assert signals['coherent_speed'] == 0
    assert signals['motion_confidence'] == pytest.approx(1)
    for name, values in shape_signals(clip, np).items():
        assert signals[name] == pytest.approx(values.mean())


def test_repeated_bands_use_shortest_equally_good_translation():
    frame = np.zeros((16, 16))
    frame[:, ::4] = 1
    clip = np.stack([frame, np.roll(frame, -1, axis=1)])
    signals = clip_signals(clip, stride=32, R=1, T=1)
    assert signals['coherent_speed'] == pytest.approx(1 / 32)


def test_inconsistent_displacement_is_not_reported_as_locomotion():
    # Each pair aligns perfectly on its own, but they require different shifts.
    frame = np.zeros((31, 31))
    frame[5:8, 5:8] = 1
    clip = np.stack([frame, np.roll(frame, 6, axis=0), frame])
    signals = clip_signals(clip, stride=32, R=5, T=2)
    assert signals['coherent_speed'] is None
    assert .45 < signals['motion_confidence'] < .55
    assert signals['deformation'] == pytest.approx(1 - signals['motion_confidence'])


@pytest.mark.parametrize('clip', [np.zeros((20, 8, 8)), np.full((20, 8, 8), .4), np.eye(8)[None]])
def test_no_usable_motion_pair(clip):
    signals = clip_signals(clip, stride=2, R=5, T=2)
    assert signals['coherent_speed'] is signals['motion_confidence'] is signals['deformation'] is None
    json.dumps(signals, allow_nan=False)
