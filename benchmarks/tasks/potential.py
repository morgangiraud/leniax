"""Compare convolution implementations on identical input and filter values."""

import math

import jax
import jax.numpy as jnp

from leniax import core


TASKS = {
    "potential_cfirst_raw_conv",
    "potential_cfirst",
    "potential_clast",
    "potential_cfirst_tcnone",
    "potential_clast_tcnone",
}


def make_run_fn(rng_key, config, multiplier, task):
    radius = int(config["world_params"]["R"] * math.log(multiplier + 2))
    channels = config["world_params"]["nb_channels"] * multiplier
    batch = config["run_params"]["nb_init_search"] * multiplier
    state_key, kernel_key = jax.random.split(rng_key)
    state = jax.random.uniform(state_key, (batch, channels, *config["render_params"]["world_size"]))
    kernel = jax.random.uniform(kernel_key, (channels, 1, 2 * radius, 2 * radius))
    kernel /= kernel.sum()

    channel_first = task.startswith("potential_cfirst")
    pad = (radius, radius - 1)
    if channel_first:
        padding = ((0, 0), (0, 0), pad, pad)
    else:
        state = state.transpose(0, 2, 3, 1)
        kernel = kernel.transpose(2, 3, 1, 0)
        padding = ((0, 0), pad, pad, (0, 0))
    jax.block_until_ready((state, kernel))

    if task == "potential_cfirst_raw_conv":
        @jax.jit
        def convolve(x, k):
            x = jnp.pad(x, padding, mode="wrap")
            return jax.lax.conv_general_dilated(x, k, (1, 1), "VALID", feature_group_count=channels)

        return lambda: convolve(state, kernel)

    indices = None if task.endswith("_tcnone") else tuple(range(channels))
    return lambda: core.get_potential(state, kernel, padding, indices, channel_first=channel_first)
