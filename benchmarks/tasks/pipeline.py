"""Compare neural rollouts with the random key split inside or outside JIT."""

import math

import jax
import jax.numpy as jnp

from leniax.neural import make_model
from leniax.runner import make_pipeline_fn


def make_run_fn(rng_key, config, multiplier, jit_rng=False):
    world, run = config["world_params"], config["run_params"]
    radius = int(world["R"] * math.log(multiplier + 2))
    channels = world["nb_channels"] * multiplier
    steps = run["max_run_iter"] * multiplier
    shape = (run["nb_init_search"] * multiplier, *config["render_params"]["world_size"], channels)
    key, model_key, init_key, target_key = jax.random.split(rng_key, 4)
    params, apply = make_model(model_key, channels, radius, hidden=4, fire_rate=None)
    cells = jax.random.uniform(init_key, shape)
    targets = jax.random.uniform(target_key, shape)

    def loss_fn(rng, preds, targets):
        return jnp.mean(jnp.square(preds["cells"] - targets)), None

    pipeline = make_pipeline_fn(steps, 1 / world["T"], apply, loss_fn, keep_all_timesteps=False)
    jax.block_until_ready((params, cells, targets))

    def evaluate(key, params, cells, targets):
        subkey, next_key = jax.random.split(key)
        loss, _ = pipeline(subkey, params, {}, cells, targets)
        # Dense updates use no randomness. Keep the split observable under JIT.
        return loss, next_key

    if jit_rng:
        evaluate = jax.jit(evaluate)
    return lambda: evaluate(key, params, cells, targets)
