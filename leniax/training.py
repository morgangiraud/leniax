"""Small JAX training helpers shared by the kernel and neural examples."""

import csv
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class AdamState(NamedTuple):
    step: jax.Array
    first: dict
    second: dict


def init_adam(params: dict) -> AdamState:
    zeros = jax.tree.map(jnp.zeros_like, params)
    return AdamState(jnp.array(0), zeros, zeros)


@jax.jit
def adam_step(params: dict, grads: dict, state: AdamState, learning_rate: float, *, weight_decay: float = 0.):
    """One bias-corrected Adam update, with optional decoupled weight decay (AdamW)."""
    step = state.step + 1
    first = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, state.first, grads)
    second = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g**2, state.second, grads)

    def update(p, m, v):
        direction = (m / (1 - 0.9**step)) / (jnp.sqrt(v / (1 - 0.999**step)) + 1e-8)
        return p - learning_rate * (direction + weight_decay * p)

    return jax.tree.map(update, params, first, second), AdamState(step, first, second)


def log_loss(save_dir, step: int, loss) -> None:
    path = Path(save_dir) / 'train' / 'loss.csv'
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('a', newline='') as stream:
        writer = csv.writer(stream)
        if not stream.tell():
            writer.writerow(('step', 'loss'))
        writer.writerow((step, float(loss)))


def save_checkpoint(save_dir, params: dict, state: AdamState) -> Path:
    """Save flat parameter dictionaries and optimizer state without pickled objects."""
    path = Path(save_dir) / f'checkpoint_{int(state.step):08d}.npz'
    path.parent.mkdir(exist_ok=True, parents=True)
    arrays = {}
    for group, tree in [('params', params), ('first', state.first), ('second', state.second)]:
        arrays.update({f'{group}.{name}': value for name, value in tree.items()})
    np.savez(path, step=state.step, **arrays)
    pattern = 'checkpoint_' + '[0-9]' * 8 + '.npz'
    for old in sorted(path.parent.glob(pattern))[:-2]:
        old.unlink()
    return path


def load_checkpoint(path) -> tuple[dict, AdamState]:
    """Restore parameters and moments for another optimization step."""
    with np.load(path, allow_pickle=False) as data:
        def group(prefix):
            return {k.removeprefix(prefix): jnp.asarray(data[k]) for k in data.files if k.startswith(prefix)}

        return group('params.'), AdamState(jnp.asarray(data['step']), group('first.'), group('second.'))
