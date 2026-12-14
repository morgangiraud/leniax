"""Replay winning Lenia starts in batches, retaining only sampled display frames."""

from collections.abc import Iterator, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from . import helpers, kernels, qd, runner, statistics
from .lenia import LeniaIndividual
from .map_elites import Elite


DESCRIPTORS = ('mass_density', 'mass_speed', 'mass_volume')


def _winning_inputs(config, batch, fft, kernel):
    """Reconstruct the same random streams and dynamic arguments as the search."""
    individuals, indices = [], []
    for elite in batch:
        meta = elite.metadata.copy()
        algo = meta['algo']
        if (meta['world_params'] != dict(config['world_params'], T=meta['world_params']['T'])
                or meta['render_params']['world_size'] != config['render_params']['world_size']
                or meta['run_params']['max_run_iter'] != config['run_params']['max_run_iter']
                or meta['run_params']['nb_init_search'] != config['run_params']['nb_init_search']
                or algo.get('fft', config['algo'].get('fft', True)) != fft):
            raise ValueError("Replay requires consistent world, initialization count, horizon and convolution across the archive")
        winners = algo.get('best_init_idxs')
        if not winners or not 0 <= winners[0] < meta['run_params']['nb_init_search']:
            raise ValueError("Missing or invalid winning start in the archive")
        indices.append(winners[0])
        # Metadata already holds the decoded genes. Do not rescale the solution.
        meta.pop('genotype', None)
        key = jnp.asarray(algo['init_rng_key'], dtype=jnp.uint32)
        individuals.append(LeniaIndividual(meta, key))

    _, (starts, *params) = qd.get_dynamic_args(config, individuals, fft, base_kernel=kernel)
    return starts[jnp.arange(len(batch)), jnp.asarray(indices)], *params


def replay(
    config: dict, elites: Sequence[Elite], *, frames: int = 64, stride: int = 2, batch_size: int = 24
) -> Iterator[tuple[Elite, np.ndarray, int, int, dict[str, float]]]:
    """Yield the elite, 8-bit clip, first frame index, lifetime and descriptor means.

    Use the first tied winning start, just as in the search. Frames are zero-based
    pre-update states ending at the archived lifetime minus one. A different
    lifetime on this backend yields an empty clip. The display takes the maximum
    across channels, while the descriptors use the original floating-point cells.
    """
    if min(frames, stride, batch_size) < 1:
        raise ValueError("Frames, stride and batch size must be positive")
    if not elites:
        return
    world, render = config['world_params'], config['render_params']
    size, steps = render['world_size'], config['run_params']['max_run_iter']
    slug = world.get('get_state_fn_slug', 'v1')
    if len(size) != 2 or slug not in ('v1', 'v2', 'simple'):
        raise ValueError("Replay supports the built-in deterministic 2D Lenia updates")
    fft = elites[0].metadata['algo'].get('fft', config['algo'].get('fft', True))
    kernel, mapping = kernels.get_kernels_and_mapping(config['kernels_params'], size, world['nb_channels'], world['R'], fft)
    update = helpers.build_update_fn(kernel.shape, mapping, slug, world.get('weighted_average', True), fft)
    compute_stats = statistics.build_compute_stats_fn(world, render)
    frames = min(frames, (steps + stride - 1) // stride)

    def simulate(cells, filters, params, weights, T, first):
        initial = runner._get_init_carry(cells[None], filters, params, weights, T)
        clip = jnp.zeros((frames, *size), dtype=jnp.uint8)

        def step(carry, t):
            state, clip = carry
            # Out-of-bounds scatters skip the warmup and unsampled frames.
            offset = t - first
            slot = jnp.where((offset >= 0) & (offset % stride == 0), offset // stride, frames)
            pixels = state['fn_params'][0][0].max(axis=0)
            clip = clip.at[slot].set(jnp.rint(255 * pixels).astype(jnp.uint8), mode='drop')
            state, frame = runner._scan_fn(state, None, update, compute_stats)
            stats = {k: frame['stats'][k] for k in ('mass', 'channel_mass', *DESCRIPTORS)}
            return (state, clip), stats

        (_, clip), stats = jax.lax.scan(step, (initial, clip), jnp.arange(steps))
        counts = statistics.check_heuristics(stats).sum(axis=0)
        return clip, counts, {k: stats[k] for k in DESCRIPTORS}

    @jax.jit
    def run(*args):
        clips, counts, histories = jax.vmap(simulate)(*args)
        return clips, qd._window_means(counts, histories)

    batch_size = min(batch_size, len(elites))
    pad_tail = next(iter(kernel.devices())).platform == 'gpu'
    for start in range(0, len(elites), batch_size):
        batch = list(elites[start:start + batch_size])
        # Avoid compiling a second GPU executable for the last partial batch.
        padded = batch + [batch[-1]] * (batch_size - len(batch)) if pad_tail else batch
        expected = np.array([e.fitness for e in padded], dtype=np.int32)
        lengths = np.minimum(frames, (expected + stride - 1) // stride)
        first = np.where(lengths > 0, expected - 1 - (lengths - 1) * stride, 0)
        clips, scores = jax.device_get(run(*_winning_inputs(config, padded, fft, kernel), first))
        for i, elite in enumerate(batch):
            actual = int(scores['N'][i, 0])
            length = lengths[i] if actual == elite.fitness else 0
            means = {k: float(scores[k][i, 0]) for k in DESCRIPTORS}
            yield elite, clips[i, :length], int(first[i]), actual, means
