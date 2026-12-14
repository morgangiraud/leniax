"""Learn a spatial Lenia kernel from successive states of a reference simulation.

Run ``python examples/optimization.py ++run_params.nb_init_search=8 run_params.max_run_iter=512``.
"""
import logging
from functools import partial
from pathlib import Path

import hydra
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import DictConfig

from leniax import helpers, initializations, utils
from leniax.kernels import get_kernels_and_mapping
from leniax.runner import normalize_fn
from leniax.training import adam_step, init_adam, log_loss, save_checkpoint

CONFIG_PATH = str(Path(__file__).resolve().parents[1] / 'conf/species/2d/1c-1k')


def kernel_and_step(config, fft):
    """Use the same growth functions and time step for simulation and training."""
    world = config['world_params']
    kernel, mapping = get_kernels_and_mapping(
        config['kernels_params'], config['render_params']['world_size'], world['nb_channels'], world['R'], fft
    )
    update = helpers.build_update_fn(
        kernel.shape, mapping, world.get('get_state_fn_slug', 'v1'), world.get('weighted_average', True), fft
    )
    growth = mapping.get_gf_params()
    weights = mapping.get_kernels_weight_per_channel()
    dt = 1 / world['T']

    def step(key, cells, kernel):
        return update(key, cells, kernel, growth, weights, dt)[0]

    return kernel, step


def simulate(config, key):
    """Keep only pre-update cells, with shape [time, initialization, channel, height, width]."""
    world = config['world_params']
    size = config['render_params']['world_size']
    runs = config['run_params'].get('nb_init_search', 8)
    if runs < 1:
        raise ValueError('Kernel optimization needs at least one initialization')
    init = initializations.register[config['algo']['init_slug']]
    key, noise = init(key, runs * world['nb_channels'], size, world['R'], config['kernels_params'][0]['gf_params'])
    initial = noise.reshape(runs, world['nb_channels'], *size)
    kernel, step = kernel_and_step(config, fft=True)

    def advance(cells, key):
        return step(key, cells, kernel), cells

    keys = jax.random.split(key, config['run_params']['max_run_iter'])
    return jax.lax.scan(advance, initial, keys)[1]


def training_batches(states, seed, repeats=4, batch_size=64):
    """Shuffle indices only. The next frame of a run is ``runs`` positions ahead."""
    frames, runs = states.shape[:2]
    if frames < 2:
        raise ValueError('Kernel optimization needs at least two frames')
    cells = states.reshape(frames * runs, *states.shape[2:])
    order = np.tile(np.arange((frames - 1) * runs), repeats)
    np.random.default_rng(seed).shuffle(order)
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        yield cells[indices], cells[indices + runs]


@partial(jax.jit, static_argnames=('step',))
def train_step(step, params, state, key, inputs, targets):
    def loss_fn(kernel):
        error = step(key, inputs, kernel) - targets
        return 0.5 * jnp.square(error).sum() / len(inputs)

    loss, gradient = jax.value_and_grad(loss_fn)(params['K'])
    gradient = normalize_fn(gradient)
    params, state = adam_step(params, {'K': gradient}, state, learning_rate=1e-4)
    return params, state, loss, gradient


def save_kernel(save_dir, iteration, kernel, gradient):
    name = save_dir / f'K-{iteration:04d}'
    np.save(name, kernel, allow_pickle=False)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout='constrained')
    for ax, image, title in zip(axes, (kernel, -gradient), ('Kernel', 'Negative gradient')):
        ax.set_title(title)
        fig.colorbar(ax.imshow(image[0, 0], interpolation='nearest'), ax=ax)
    fig.savefig(name.with_suffix('.png'))
    plt.close(fig)


@hydra.main(version_base='1.1', config_path=CONFIG_PATH, config_name='orbium')
def run(omegaConf: DictConfig) -> None:
    config = utils.get_container(omegaConf, CONFIG_PATH)
    utils.set_log_level(config)
    save_dir = Path.cwd()
    seed = config['run_params']['seed']
    key, simulation_key, kernel_key = jax.random.split(utils.seed_everything(seed), 3)
    states = simulate(config, simulation_key)
    spatial, step = kernel_and_step(config, fft=False)
    kernel = jax.random.uniform(kernel_key, spatial.shape)
    params = {'K': kernel / kernel.sum(axis=(-2, -1), keepdims=True)}
    state = init_adam(params)

    for i, (inputs, targets) in enumerate(training_batches(states, seed)):
        key, subkey = jax.random.split(key)
        params, state, loss, gradient = train_step(step, params, state, subkey, inputs, targets)
        log_loss(save_dir, i, loss)
        if i % 20 == 0:
            logging.info("Iteration %d, loss %g", i, loss)
            save_kernel(save_dir, i, params['K'], gradient)
        if i % 512 == 0:
            save_checkpoint(save_dir, params, state)

    # Preserve the final model even when training ends between snapshots.
    if i % 20:
        save_kernel(save_dir, i, params['K'], gradient)
    if i % 512:
        save_checkpoint(save_dir, params, state)


if __name__ == '__main__':
    run()
