import jax
import jax.numpy as jnp
import numpy as np
import pytest

from leniax.neural import make_model
from leniax.runner import make_gradient_fn, make_pipeline_fn


def test_each_channel_gets_identity_and_both_sobel_filters():
    key = jax.random.PRNGKey(1)
    params, apply = make_model(key, 4)
    assert "K" not in params
    y, x = jnp.indices((5, 6))
    slopes = jnp.arange(1, 5)
    cells = ((x + 2 * y)[..., None] * slopes)[None].astype(jnp.float32)
    _, _, potential = apply({"params": params}, key, cells)
    np.testing.assert_array_equal(potential[..., ::3], cells)
    np.testing.assert_array_equal(potential[0, 2, 2, 1::3], slopes)
    np.testing.assert_array_equal(potential[0, 2, 2, 2::3], 2 * slopes)


def test_living_mask_checks_before_and_after_update():
    key = jax.random.PRNGKey(2)
    params, apply = make_model(key, 4, fire_rate=1.0)
    cells = jnp.zeros((1, 7, 7, 4)).at[0, 3, 3, 3].set(1)
    params["b2"] = jnp.ones(4)
    grown, _, _ = apply({"params": params}, key, cells)
    np.testing.assert_array_equal(grown[..., 0], np.pad(np.ones((1, 3, 3)), ((0, 0), (2, 2), (2, 2))))
    params["b2"] = -jnp.ones(4)
    dead, _, _ = apply({"params": params}, key, cells)
    np.testing.assert_array_equal(dead, 0)


@pytest.mark.parametrize("radius", [None, 2])
def test_pipeline_backpropagates_through_perception_and_layers(radius):
    key = jax.random.PRNGKey(3)
    params, apply = make_model(key, 4, radius, hidden=8, fire_rate=1.0)
    if radius is not None:
        np.testing.assert_allclose(params["K"].sum(axis=(0, 1, 2)), 1, atol=1e-6)
    cells = jnp.ones((1, 5, 6, 4))
    initial, _, _ = apply({"params": params}, key, cells)
    np.testing.assert_array_equal(initial, cells)

    # The output layer starts at zero, so turn it on before checking upstream gradients.
    params["w1"] = jnp.full_like(params["w1"], 0.01)
    params["w2"] = jnp.full_like(params["w2"], 0.01)

    def loss_fn(key, preds, targets):
        return jnp.mean(preds["cells"] ** 2), None

    pipeline = make_pipeline_fn(3, 1.0, apply, loss_fn, keep_all_timesteps=False)
    (loss, _), grads = make_gradient_fn(pipeline, normalize=False)(key, params, {}, cells, {})
    assert loss > 1
    for name in params:
        assert jnp.isfinite(grads[name]).all() and jnp.linalg.norm(grads[name]) > 0
