"""Time a full trajectory or the gradient of its terminal loss."""

import math

import jax
import jax.numpy as jnp

from leniax import helpers, runner, statistics
from leniax.kernels import get_kernels_and_mapping


def make_run_fn(rng_key, config, multiplier, gradient=False):
    world = config["world_params"]
    world["R"] = int(world["R"] * math.log(multiplier + 2))
    world["nb_channels"] *= multiplier
    size = config["render_params"]["world_size"]
    steps = config["run_params"]["max_run_iter"] * multiplier
    batch = config["run_params"]["nb_init_search"] * multiplier
    fft = config["bench"]["fft"]

    # The benchmark uses the same filter template on each channel.
    filters = [
        dict(config["kernels_params"][0], c_in=c, c_out=c)
        for c in range(world["nb_channels"]) for _ in range(config["bench"]["nb_k"])
    ]
    kernel, mapping = get_kernels_and_mapping(filters, size, world["nb_channels"], world["R"], fft)
    update = helpers.build_update_fn(
        kernel.shape, mapping, world.get("get_state_fn_slug", "v1"), world.get("weighted_average", True), fft
    )
    key, init_key = jax.random.split(rng_key)
    cells = jax.random.uniform(init_key, (batch, world["nb_channels"], *size))
    params = mapping.get_gf_params()
    weights = mapping.get_kernels_weight_per_channel()
    jax.block_until_ready((cells, kernel, params, weights, key))

    if gradient:
        def apply(variables, key, state, dt):
            return update(key, state, variables["kernel"], variables["params"], variables["weights"], dt)

        def loss(key, predicted, target):
            return jnp.mean(jnp.square(predicted["cells"] - target)), None

        pipeline = runner.make_pipeline_fn(steps, 1 / world["T"], apply, loss, keep_all_timesteps=False)
        grad = runner.make_gradient_fn(pipeline, normalize=False)
        return lambda: grad(key, params, {"kernel": kernel, "weights": weights}, cells, cells)

    stats = statistics.build_compute_stats_fn(world, config["render_params"])
    return lambda: runner.run_scan(key, cells, kernel, params, weights, world["T"], steps, world["R"], update, stats)
