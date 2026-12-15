"""Periodic shape and motion signals for saved clips and winning starts."""

import math

import jax
import jax.numpy as jnp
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


def _motion(frames, interval, R, T, xp):
    """Normalized circular correlation across frame pairs about 32 steps apart.

    A missing measurement is -1 inside the numerical search and None in the
    atlas. All-zero padding and spatially uniform frames have no valid pairs.
    """
    lag = max(1, round(32 / interval))
    if len(frames) <= lag:
        return dict.fromkeys(MOTION, -1.)
    h, w = frames.shape[1:]
    textured = xp.ptp(frames, axis=(1, 2)) > 0
    valid = textured[lag:] & textured[:-lag]
    transform = fft if xp is np else xp.fft
    centered = frames - frames.mean(axis=(1, 2), keepdims=True)
    spectrum = transform.rfft2(centered)
    norm = xp.sqrt((centered**2).sum(axis=(1, 2)))
    cross = spectrum[lag:] * spectrum[:-lag].conj()
    weights = valid / xp.maximum(norm[lag:] * norm[:-lag], 1e-12)
    average = (cross * weights[:, None, None]).sum(axis=0) / xp.maximum(valid.sum(), 1)
    corr = transform.irfft2(average, s=(h, w))
    peak = xp.clip(corr.max(), 0., 1.)
    # Repeated patterns can have several equally good translations. Pick the
    # shortest periodic displacement rather than the first positive FFT index.
    y, x = xp.arange(h), xp.arange(w)
    squared = xp.minimum(y, h - y)[:, None]**2 + xp.minimum(x, w - x)[None, :]**2
    distance = xp.sqrt(xp.where(corr >= corr.max() - 1e-6, squared, h**2 + w**2).min())
    speed = distance * T / (lag * interval * R)
    return {
        'coherent_speed': xp.where(valid.any() & (peak > .8), speed, -1.),
        'motion_confidence': xp.where(valid.any(), peak, -1.),
        'deformation': xp.where(valid.any(), 1 - peak, -1.),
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
    motion = _motion(frames[::step], stride * step, R, T, np)
    result.update({key: float(value) if value >= 0 else None for key, value in motion.items()})
    return result


def build_motion_replay(update, R):
    """Replay only the first winning start per candidate for temporal axes.

    Match every second frame of the default atlas (64 samples, stride 2).
    Holding this history for all starting states would multiply search memory
    by the number of starts. Deterministic updates do not require a random key.
    """
    def one(starts, kernel, params, weights, T, counts):
        count = counts.max()
        cells = starts[counts.argmax()][None]
        first = jnp.maximum(count - 127, (count - 1) % 2)
        clip = jnp.zeros((32, *cells.shape[2:]), dtype=jnp.uint8)

        def step(t, carry):
            cells, clip = carry
            offset = t - first
            slot = jnp.where((offset >= 0) & (offset % 4 == 0), offset // 4, len(clip))
            pixels = jnp.rint(255 * cells[0].max(axis=0)).astype(jnp.uint8)
            clip = clip.at[slot].set(pixels, mode='drop')
            cells, _, _ = update(None, cells, kernel, params, weights, 1. / T)
            return cells, clip

        _, clip = jax.lax.fori_loop(0, count, step, (cells, clip))
        return _motion(clip.astype(jnp.float32) / 255, 4, R, T, jnp)

    return jax.jit(jax.vmap(one))
