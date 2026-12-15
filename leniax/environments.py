"""Matched, single-channel source worlds for the initialization screen.

Shapes and lattice counts use (height, width). Run
`JAX_PLATFORMS=cpu python -m leniax.environments` to reproduce the fixed
normalization bounds from independent fields. No calibration runs during search.
"""

from functools import partial
from math import ceil

import jax
import jax.numpy as jnp
import numpy as np

from . import initializations
from .perlin import interpolant

# Pooled 0.1% and 99.9% quantiles, indexed by nominal spacing in kernel radii.
_BOUNDS = {1: (-0.790276, 0.790727), 2: (-0.788556, 0.788423), 4: (-0.784284, 0.794212)}
# Retain the pilot assignment in each of the two 256-rule cohorts.
_ORDER = np.random.default_rng(8927).permutation(256).astype(np.int32)
# Each original level spans two consecutive positions of a 16-draw schedule.
_WEIGHTED = {
    "low": np.repeat(np.arange(8), [4, 4, 2, 2, 1, 1, 1, 1]),
    "extremes": np.repeat(np.arange(8), [3, 3, 1, 1, 1, 1, 3, 3]),
}


def lattice(shape: tuple[int, int], initializer: str, spacing_R: int | None, *, radius: int = 13) -> tuple[int, int]:
    """Return the texture lattice counts. Divide each extent by its count for realized spacing."""
    h, w = shape
    if min(h, w, radius) <= 0:
        raise ValueError("World dimensions and radius must be positive")
    if initializer == "pilot":
        if spacing_R is not None:
            raise ValueError("Pilot uses native spacing")
        return max(1, h // (3 * ceil(radius))), max(1, w // (2 * ceil(radius)))
    if initializer not in ("full", "envelope", "patches") or spacing_R is None or spacing_R not in _BOUNDS:
        raise ValueError("Expected full, envelope or patches with spacing 1, 2 or 4")
    spacing = radius * spacing_R
    return max(1, round(h / spacing)), max(1, round(w / spacing))


def _corners(shape, counts):
    """The four surrounding toroidal lattice nodes and pixel offsets in lattice units."""
    y = jnp.arange(shape[0], dtype=jnp.float32)[:, None] * (counts[0] / shape[0])
    x = jnp.arange(shape[1], dtype=jnp.float32)[None, :] * (counts[1] / shape[1])
    for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
        row, col = y.astype(jnp.int32) + i, x.astype(jnp.int32) + j
        yield (row % counts[0], col % counts[1]), y - row, x - col


def _interpolate(shape, nodes, *, gradients=False):
    """Quintic interpolation of periodic amplitudes or Perlin gradient dot products."""
    corners = tuple(_corners(shape, nodes.shape[-2:]))
    _, y, x = corners[0]
    if gradients:
        gy, gx = jnp.cos(nodes), jnp.sin(nodes)
        a, b, c, d = (gy[:, row, col] * dy + gx[:, row, col] * dx for (row, col), dy, dx in corners)
    else:
        a, b, c, d = (nodes[:, row, col] for (row, col), _, _ in corners)
    ty, tx = interpolant(y), interpolant(x)
    return ((1 - ty) * a + ty * b) * (1 - tx) + ((1 - ty) * c + ty * d) * tx


def _noise(shape, angles):
    return jnp.sqrt(2.) * _interpolate(shape, angles, gradients=True)


def _patches(shape, gains, jitter, radius):
    """Flat cores to 2R with cosine skirts to 3R, including across the seams."""
    ny, nx = gains.shape[-2:]
    jy, jx = jitter
    result = 0.
    for (row, col), dy, dx in _corners(shape, (ny, nx)):
        y = dy * (shape[0] / ny) - jy[:, row, col]
        x = dx * (shape[1] / nx) - jx[:, row, col]
        t = jnp.clip(jnp.sqrt(y**2 + x**2) / radius - 2, 0., 1.)
        # At 128² the four cores are separate but the tapers can overlap.
        result = jnp.maximum(result, gains[:, row, col] * (0.5 + 0.5 * jnp.cos(jnp.pi * t)))
    return result


def _choice(index, seed, period=8):
    return (jnp.asarray(_ORDER)[index % 256] + 3 * (seed - 501)) % period


def _levels(m):
    # Average each consecutive group of four in the original 32-point schedule.
    return m + ((4 * jnp.arange(8, dtype=jnp.float32) + 1.5) / 32) * (jnp.minimum(1., 3 * m) - m)


def _reweight(indices, phase, schedule):
    if schedule == "uniform":
        return indices
    return jnp.asarray(_WEIGHTED[schedule])[2 * indices + phase % 2]


def _schedule(choice, starts, schedule="uniform"):
    if starts == 1:
        return _reweight(choice[None] % 8, choice // 8, schedule)
    if starts == 2:
        return _reweight(choice % 4 + jnp.array([0, 4]), choice // 4, schedule)
    if starts <= 0 or starts % 8:
        raise ValueError("Use one, two or a positive multiple of eight starts")
    indices = jnp.repeat(jnp.arange(8), starts // 8)
    # Eight starts take the even or odd slots. With more starts alternate
    # within each repeated level so each pair covers both slots.
    phase = choice if starts == 8 else choice + jnp.arange(starts)
    return _reweight(indices, phase, schedule)


def _local_gains(key, levels, choice, starts, shape, radius, schedule="uniform"):
    ny, nx = (max(2, round(size / (8 * radius))) for size in shape)
    # Distribute any remainder across rules, then randomize spatial placement.
    slots = jnp.arange(starts * ny * nx)
    # Each block of eight visits all levels. Rotate complementary halves of
    # the weighted schedule without changing the spatial permutation.
    indices = _reweight((choice + slots) % 8, choice + slots // 8, schedule)
    return levels[jax.random.permutation(key, indices)].reshape(starts, ny, nx)


@partial(jax.jit, static_argnames=("shape", "starts", "initializer", "spacing_R", "radius", "schedule"))
def generate(params: jax.Array, indices: jax.Array, seed: int, shape: tuple[int, int], starts: int,
             initializer: str, spacing_R: int | None, *, radius: int = 13, schedule: str = "uniform") -> jax.Array:
    """Generate float32 [batch, starts, 1, height, width] worlds for paired trials.

    `params` contains the raw (m, s) pairs. Use stable panel indices 0..255 for
    archived rules and 256..511 for fresh ones, regardless of batch ordering.
    Pass None for pilot spacing. Full, envelope and patches share the same
    texture for fixed indices, seed, shape, starts and spacing. Gain levels
    0..7 have equal frequency under `uniform`. The `low` and `extremes` weights
    per 16 draws are (4,4,2,2,1,1,1,1) and (3,3,1,1,1,1,3,3), respectively.
    Half schedules alternate by rule and seed. Only gains change between them.
    """
    counts = lattice(shape, initializer, spacing_R, radius=radius)
    if schedule != "uniform":
        if schedule not in _WEIGHTED:
            raise ValueError("Expected uniform, low or extremes")
        if initializer == "pilot":
            raise ValueError("Pilot uses the uniform schedule")
    if params.shape != (indices.size, 2) or indices.ndim != 1:
        raise ValueError("Expected [batch, 2] params and [batch] indices")
    root = jax.random.PRNGKey(seed)

    def one(m, index):
        key = jax.random.fold_in(root, index)
        # Single starts need all 16 slots across a cohort for weighted draws.
        period = 16 if starts == 1 and initializer == "full" and schedule != "uniform" else 8
        levels, choice = _levels(m), _choice(index, seed, period)
        gains = levels[_schedule(choice, starts, schedule)]
        if initializer == "pilot":
            return initializations._perlin(key, starts, list(shape), radius, gains)[1]
        texture, order, offsets = jax.random.split(key, 3)
        angles = 2 * jnp.pi * jax.random.uniform(texture, (starts, *counts), dtype=jnp.float32)
        lo, hi = _BOUNDS[spacing_R]
        field = jnp.clip((_noise(shape, angles) - lo) / (hi - lo), 0., 1.)
        if initializer == "full":
            amplitude = gains[:, None, None]
        else:
            local = _local_gains(order, levels, choice, starts, shape, radius, schedule)
            if initializer == "envelope":
                amplitude = _interpolate(shape, local)
            else:
                # ±0.4R keeps the full-intensity cores disjoint even at 128².
                jitter = jax.random.uniform(offsets, (2, *local.shape), dtype=jnp.float32, minval=-0.4, maxval=0.4) * radius
                amplitude = _patches(shape, local, jitter, radius)
        return (field * amplitude)[:, None]

    return jax.vmap(one)(params[:, 0].astype(jnp.float32), indices).astype(jnp.float32)


if __name__ == "__main__":
    # Use NumPy for the angle draws so the reference sample is independent
    # of the JAX random number generator and the search seeds.
    rng = np.random.default_rng(19037)
    for scale in _BOUNDS:
        size = (256, 256)
        res = lattice(size, "full", scale)
        sample = np.empty((16, 64, *size), np.float32)
        for batch in sample:
            angles = rng.uniform(0, 2 * np.pi, (len(batch), *res)).astype(np.float32)
            batch[:] = _noise(size, jnp.asarray(angles))
        low, high = np.quantile(sample, (0.001, 0.999), overwrite_input=True)
        print(f"{scale}: ({low:.6f}, {high:.6f})")
