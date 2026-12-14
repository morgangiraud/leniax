import jax
import jax.numpy as jnp
import numpy as np
import pytest

from leniax import initializations as init


@pytest.mark.parametrize("initialize", [init.random_uniform, init.perlin, init.cropped_perlin])
@pytest.mark.parametrize("key_fn,size,radius,starts,channels", [
    (jax.random.PRNGKey, [128, 128], 13, 32, 1),
    (jax.random.key, [35, 43], 3.5, 2, 3),
])
def test_batch_matches_individual_initializations(initialize, key_fn, size, radius, starts, channels):
    params = [[0.12278191, 0.017], [0.17, 0.015], [0.45128351, 0.032]]
    keys = jax.random.split(key_fn(7), len(params))
    count = starts * channels
    new_keys, cells = init.initialize_batch(initialize, keys, count, size, radius, params)
    expected = [initialize(key, count, size, radius, gf) for key, gf in zip(keys, params)]
    assert new_keys.dtype == keys.dtype
    assert cells.shape == (len(params), count, 1, *size)
    np.testing.assert_array_equal(jax.random.key_data(new_keys), jnp.stack([jax.random.key_data(k) for k, _ in expected]))
    np.testing.assert_array_equal(cells, jnp.stack([noise for _, noise in expected]))
