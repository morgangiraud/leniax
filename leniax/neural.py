"""Neural cellular automata on NHWC arrays, with fixed or learned perception."""

import logging
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from . import colormaps, utils
from .helpers import build_get_potential_fn
from .runner import make_gradient_fn, make_pipeline_fn
from .training import adam_step, init_adam, log_loss, save_checkpoint
from .video import render_video


def _sobel_kernels(channels):
    dx = jnp.outer(jnp.array([1, 2, 1]), jnp.array([-1, 0, 1])) / 8
    identity = jnp.zeros((3, 3)).at[1, 1].set(1)
    # Grouped convolution assigns consecutive outputs to each input channel.
    # Tile the whole triplet, since repeating individual filters mixes up the groups.
    return jnp.tile(jnp.stack([identity, dx, dx.T], axis=-1), channels)[:, :, None, :]


def _alive(cells):
    alpha = cells[..., 3:4]
    return jax.lax.reduce_window(alpha, -jnp.inf, jax.lax.max, (1, 3, 3, 1), (1, 1, 1, 1), "SAME") > 0.1


def make_model(key, channels, radius=None, *, hidden=128, fire_rate=0.5):
    """Build parameters and a pipeline update. A radius enables learned filters.

    Set fire_rate to None for a dense update without stochastic or alpha masks.
    """
    if fire_rate is not None and channels < 4:
        raise ValueError("The living mask requires an RGBA state with at least four channels")
    kernel_key, layer_key = jax.random.split(key)
    params = {}
    if radius is None:
        kernels = _sobel_kernels(channels)
    else:
        # At least 32 outputs, with an equal number per input channel.
        outputs = ((32 + channels - 1) // channels) * channels
        kernels = jax.random.uniform(kernel_key, (2 * radius, 2 * radius, 1, outputs))
        params["K"] = kernels / kernels.sum(axis=(0, 1, 2), keepdims=True)
    potential_fn = build_get_potential_fn(kernels.shape, fft=False, channel_first=False)
    params.update(
        w1=jax.nn.initializers.lecun_normal()(layer_key, (kernels.shape[-1], hidden)),
        b1=jnp.zeros(hidden),
        w2=jnp.zeros((hidden, channels)),
        b2=jnp.zeros(channels),
    )

    def apply(variables, rng_key, cells, dt=1.0):
        p = variables["params"]
        potential = potential_fn(cells, p["K"] if radius is not None else kernels)
        # A dense layer at each pixel is a 1x1 convolution.
        features = jax.nn.relu(potential @ p["w1"] + p["b1"])
        field = features @ p["w2"] + p["b2"]
        if fire_rate is not None:
            field *= jax.random.uniform(rng_key, cells[..., :1].shape) <= fire_rate
        updated = cells + dt * field
        if fire_rate is not None:
            updated *= _alive(cells) & _alive(updated)
        return updated, field, potential

    return params, apply


def _target(path, height, width):
    pad = min(16, min(height, width) // 4)
    with Image.open(path) as source:
        source.thumbnail((width - 2 * pad, height - 2 * pad), Image.Resampling.LANCZOS)
        rgba = np.asarray(source.convert("RGBA"), dtype=np.float32) / 255
    rgba[..., :3] *= rgba[..., 3:]
    y, x = (height - rgba.shape[0]) // 2, (width - rgba.shape[1]) // 2
    return jnp.zeros((1, height, width, 4)).at[:, y:y + rgba.shape[0], x:x + rgba.shape[1]].set(rgba)


def _on_white(cells):
    return cells[..., :3] + 1 - jnp.clip(cells[..., 3:4], 0, 1)


def train(cfg, config_path, *, learn_kernels):
    """Train a gecko from one live cell and save periodic previews and checkpoints."""
    config = utils.get_container(cfg, config_path)
    utils.set_log_level(config)
    utils.print_config(config)
    world, run, render = config["world_params"], config["run_params"], config["render_params"]
    key = utils.seed_everything(run["seed"])
    save_dir = Path.cwd()
    cmaps = [colormaps.get(name) for name in render["colormaps"]]
    height, width = render["world_size"]
    batch, channels = run["nb_init_search"], world["nb_channels"]
    steps, dt = run["max_run_iter"], 1 / world["T"]
    targets = {"cells": _target(Path(config_path) / "emoji_u1f98e.png", height, width)}
    cells = jnp.zeros((batch, height, width, channels)).at[:, height // 2, width // 2, 3:].set(1)

    def loss_fn(rng, preds, targets):
        states = preds["cells"]
        index = jax.random.randint(rng, (), int(0.8 * steps), steps)
        rgba = states[index, ..., :4]
        loss = jnp.mean(jnp.square(rgba - targets["cells"]))
        if learn_kernels:
            loss += 1e-5 * jnp.mean(jnp.abs(rgba - jnp.clip(rgba, 0, 1)))
        return loss, states[-1]

    def video_fn(rng, preds, targets):
        return 0.0, jnp.moveaxis(_on_white(preds["cells"][:, 0]), -1, 1)

    key, model_key = jax.random.split(key)
    params, apply = make_model(model_key, channels, world["R"] if learn_kernels else None)
    state = init_adam(params)
    gradient = make_gradient_fn(make_pipeline_fn(steps, dt, apply, loss_fn))
    evaluate = make_pipeline_fn(4 * steps, dt, apply, video_fn)
    for i in range(run["nb_epochs"]):
        key, train_key, eval_key = jax.random.split(key, 3)
        (loss, [final]), grads = gradient(train_key, params, {}, cells, targets)
        lr = 1e-3 if i < (5000 if learn_kernels else 2000) else 1e-4
        params, state = adam_step(params, grads, state, lr, weight_decay=1e-4 if learn_kernels else 0.0)
        log_loss(save_dir, i, loss)
        if i % 20 == 0:
            logging.info("Iteration %d, loss %s", i, loss)
            before, after = np.asarray(_on_white(jnp.stack([cells, final])))
            montage = np.vstack([np.hstack(before), np.hstack(after)])
            Image.fromarray(np.uint8(255 * montage.clip(0, 1))).save(save_dir / f"batch_{i:04d}.png")
        if i % 500 == 0:
            _, [frames] = evaluate(eval_key, params, {}, cells[:1], targets)
            render_video(str(save_dir), frames, render, cmaps, prefix=f"{i:04d}_neural_lenia")
        if i % 500 == 0 or i + 1 == run["nb_epochs"]:
            save_checkpoint(save_dir, params, state)
        if learn_kernels and batch > 1:
            # Reuse up to four grown states while preserving the first untouched seed.
            count = min(4, batch - 1)
            cells = cells.at[-count:].set(final[1:1 + count])
