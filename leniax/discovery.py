"""Source observation and isolated replay for organism discovery."""

import json
from dataclasses import dataclass
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np

from . import helpers, kernels

RADIUS = 13
TIME = 10


def localized(frame: np.ndarray, radius: int = RADIUS) -> bool:
    """Require living support and a kernel diameter of clear space on both periodic axes."""
    if frame.ndim not in (2, 3) or radius <= 0:
        raise ValueError('Expected [channels, height, width] or [height, width] and a positive radius')
    if not np.isfinite(frame).all():
        return False
    support = frame > 1e-7
    if frame.ndim == 3:
        support = support.any(axis=0)
    for axis in (0, 1):
        occupied = support.any(axis=axis)
        sites = np.flatnonzero(occupied)
        if not sites.size or np.diff(sites, append=sites[0] + len(occupied)).max() <= 2 * radius:
            return False
    return True


@dataclass(frozen=True)
class RuleFamily:
    """Shared filters for rules whose growth parameters, weights or T can evolve.

    A row contains (m, s) pairs in input-channel order, one h per kernel, then T.
    The default single-channel family needs just the two growth parameters.
    """

    filters: str
    channels: int
    version: str
    weighted: bool

    @classmethod
    def from_config(cls, config):
        world = config['world_params']
        ordered = sorted(config['kernels_params'], key=lambda k: k['c_in'])
        return cls(json.dumps(ordered, sort_keys=True), world['nb_channels'], world['get_state_fn_slug'],
                   world['weighted_average'])

    @property
    def kernels(self):
        return json.loads(self.filters)


def simulator(shape: tuple[int, int], family: RuleFamily | None = None):
    """Cache a full-FFT step per family, crop size and selected device."""
    return _simulator(shape, family, jax.default_device.value)


@lru_cache
def _simulator(shape, family, device):
    if family is None:
        filters = [dict(k_slug='circle_2d', k_params=[1, [1.]], kf_slug='poly_quad', kf_params=[4],
                        gf_slug='poly_quad4', gf_params=[.17, .015], h=1, c_in=0, c_out=0)]
        version, channels, weighted = 'v1', 1, True
    else:
        filters = family.kernels
        version, channels, weighted = family.version, family.channels, family.weighted
    kernel, mapping = kernels.get_kernels_and_mapping(filters, list(shape), channels, RADIUS, True)
    kernel = kernel.astype(jnp.complex64)
    update = helpers.build_update_fn(kernel.shape, mapping, version, weighted, True)
    n = len(filters)
    outputs = jnp.asarray([f['c_out'] for f in filters])
    connections = jax.nn.one_hot(outputs, channels, dtype=jnp.float32).T

    @jax.vmap
    def step(worlds, params):
        params = params.astype(jnp.float32)
        growth = params[:2*n].reshape(n, 2)
        weights = connections if family is None else connections * params[2*n:3*n]
        dt = 1. / TIME if family is None else 1. / params[-1]
        return update(None, worlds, kernel, growth, weights, dt)[:2]

    return step


def observe(worlds, params, steps=512, cadence=16, *, family=None):
    """Return initial statistics and unquantized snapshots [time, rule, start, C, H, W].

    No global survival heuristic is applied. A dying population or a growing
    colony can still contain a recoverable individual.
    """
    if steps < 1 or cadence < 1 or steps % cadence:
        raise ValueError('Observation steps must be a positive multiple of cadence')
    step = simulator(worlds.shape[-2:], family)
    return _observe(step, worlds, params, steps, cadence)


@partial(jax.jit, static_argnums=(0, 3, 4))
def _observe(step, worlds, params, steps, cadence):
    def record(x, _):
        x = jax.lax.fori_loop(0, cadence, lambda i, s: step(s, params)[0], x)
        return x, x

    _, field = step(worlds, params)
    axes = (-3, -2, -1)
    stats = dict(intensity=worlds.mean(axes), occupied=(worlds > 1e-7).mean(axes),
                 growth=field.mean(axes), growth_std=field.std(axes), growing=(field > 0).mean(axes))
    _, frames = jax.lax.scan(record, worlds, None, length=steps // cadence)
    return stats, frames


def replay(states, params, steps, *, family=None):
    """Advance independent [batch, C, H, W] crops and return state and the last 64 odd frames.

    Only the behavior clip is quantized. Continue the second stage directly
    from the floating-point state returned by the first.
    """
    if steps < 128:
        raise ValueError('Need at least 128 simulation steps for the behavior clip')
    return _replay(simulator(states.shape[-2:], family), states, params, steps)


@partial(jax.jit, static_argnums=(0, 3))
def _replay(step, states, params, steps):
    def advance(i, x):
        return step(x, params)[0]

    def sample(x, _):
        odd = advance(0, x)
        return advance(1, odd), jnp.rint(odd[:, 0].max(axis=1) * 255).astype(jnp.uint8)

    x = jax.lax.fori_loop(0, steps - 128, advance, states[:, None])
    final, clips = jax.lax.scan(sample, x, None, length=64)
    return final[:, 0], clips.swapaxes(0, 1)
