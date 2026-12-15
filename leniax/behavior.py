"""Periodic shape and motion signals for isolated replay clips."""

import math

import numpy as np
from scipy import fft

from .shape import shape_signals


MOTION = ('coherent_speed', 'deformation', 'motion_confidence')


def signal_bounds(axis: str, bins: int) -> list[float]:
    """Raw range for a normalized behavior axis, after grid size overrides."""
    name = axis.removeprefix('behaviours.')
    if name in MOTION:
        if bins < 2:
            raise ValueError('Motion axes need at least two bins to distinguish missing measurements from zero')
        # Reserve bin 0 for missing motion (-1). A measured zero must land
        # in bin 1 even if floating-point division rounds down (e.g. 25 bins).
        lo = -1 / (bins - 1)
        if -lo / (1 - lo) * bins < 1:
            lo -= math.ulp(1.)
        return [lo, 1.]
    return [0., {'compactness': 1.05, 'mass_volume': 10.}.get(name, 1.)]


def _motion(frames, interval, R, T):
    """Normalized circular correlation across frame pairs about 32 steps apart.

    A missing measurement is -1 inside the numerical search and None in the
    atlas. All-zero padding and spatially uniform frames have no valid pairs.
    """
    lag = max(1, round(32 / interval))
    if len(frames) <= lag:
        return dict.fromkeys(MOTION, -1.)
    h, w = frames.shape[1:]
    textured = np.ptp(frames, axis=(1, 2)) > 0
    valid = textured[lag:] & textured[:-lag]
    centered = frames - frames.mean(axis=(1, 2), keepdims=True)
    spectrum = fft.rfft2(centered)
    norm = np.sqrt((centered**2).sum(axis=(1, 2)))
    cross = spectrum[lag:] * spectrum[:-lag].conj()
    weights = valid / np.maximum(norm[lag:] * norm[:-lag], 1e-12)
    average = (cross * weights[:, None, None]).sum(axis=0) / np.maximum(valid.sum(), 1)
    corr = fft.irfft2(average, s=(h, w))
    peak = np.clip(corr.max(), 0., 1.)
    # Repeated patterns can have several equally good translations. Pick the
    # shortest periodic displacement rather than the first positive FFT index.
    y, x = np.arange(h), np.arange(w)
    squared = np.minimum(y, h - y)[:, None]**2 + np.minimum(x, w - x)[None, :]**2
    distance = np.sqrt(np.where(corr >= corr.max() - 1e-6, squared, h**2 + w**2).min())
    speed = distance * T / (lag * interval * R)
    return {
        'coherent_speed': np.where(valid.any() & (peak > .8), speed, -1.),
        'motion_confidence': np.where(valid.any(), peak, -1.),
        'deformation': np.where(valid.any(), 1 - peak, -1.),
    }


def clip_signals(clip: np.ndarray, stride: int, R: float, T: float) -> dict[str, float | None]:
    """Measure a [frames, height, width] uint8 or unit-intensity float clip.

    Shape estimates average every saved frame. Speed is in kernel radii per
    simulation time unit. A weak match still measures deformation, but leaves
    speed unknown. Short or featureless clips have no usable motion pairs.
    """
    if clip.ndim != 3 or not all(clip.shape) or stride < 1 or R <= 0 or T <= 0:
        raise ValueError('Expected a nonempty grayscale clip and positive stride, R and T')
    frames = clip.astype(np.float32) / 255 if clip.dtype == np.uint8 else clip
    result: dict[str, float | None] = {name: float(values.mean()) for name, values in shape_signals(frames, np).items()}
    step = max(1, round(4 / stride))
    motion = _motion(frames[::step], stride * step, R, T)
    result.update({key: float(value) if value >= 0 else None for key, value in motion.items()})
    return result
