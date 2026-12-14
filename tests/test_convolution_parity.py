"""Periodic convolution should give the same result for both Leniax backends."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from leniax import core, helpers, kernels


def raw(weights, channel=0):
    return dict(c_in=channel, c_out=channel, h=1, k_slug="raw", k_params=[weights],
                kf_slug="", kf_params=[], gf_slug="identity", gf_params=[])


def potential(cells, params, fft, channel_first=True):
    K, mapping = kernels.get_kernels_and_mapping(params, cells.shape[2:], cells.shape[1], R=2, fft=fft)
    if not channel_first:
        cells = jnp.moveaxis(cells, 1, -1)
        K = K.transpose(0, 3, 4, 1, 2) if fft else K.transpose(2, 3, 1, 0)
    fn = helpers.build_get_potential_fn(K.shape, mapping.true_channels, fft, channel_first)
    value = fn(cells, K)
    return value if channel_first else jnp.moveaxis(value, -1, 1)


def reference(cells, weights):
    """Evaluate a single spatial filter by shifting the input for each tap."""
    center = np.array(weights.shape) // 2
    axes = tuple(range(1, cells.ndim))
    return sum(weights[idx] * np.roll(cells, idx - center, axis=axes) for idx in np.ndindex(weights.shape))


def test_identity_on_even_grid():
    cells = jnp.zeros((1, 1, 8, 8)).at[0, 0, 4, 4].set(1.)
    identity = np.zeros((3, 3))
    identity[1, 1] = 1.
    for fft in [False, True]:
        np.testing.assert_allclose(potential(cells, [raw(identity)], fft), cells, atol=1e-6)


@pytest.mark.parametrize("channel_first", [True, False])
@pytest.mark.parametrize("world", [(8, 9), (9, 8)])
def test_periodic_sparse_asymmetric_filters(world, channel_first):
    cells = np.random.default_rng(1).random((2, 2, *world), dtype=np.float32)
    odd = np.array([[0, 0, 1], [0, 0, 0], [-1, 0, 0]], dtype=np.float32)
    even = np.array([[0, 2, 0, 0], [0, 0, 0, -1]], dtype=np.float32)
    # Mixed filter sizes, uneven channel counts, and a gap in the odd filter.
    params = [raw(even, 1), raw(odd), raw(even)]
    expected = np.stack([reference(cells[:, 0], odd), reference(cells[:, 0], even),
                         reference(cells[:, 1], even)], axis=1)
    for fft in [False, True]:
        actual = potential(jnp.asarray(cells), params, fft, channel_first)
        np.testing.assert_allclose(actual, expected, atol=1e-6)
    assert [param["c_in"] for param in params] == [1, 0, 0]


def test_circular_kernel_and_input_gradient_on_odd_grid():
    cells = jax.random.uniform(jax.random.PRNGKey(0), (1, 1, 9, 9))
    params = [dict(raw([]), k_slug="circle_2d", k_params=[1., [1.]], kf_slug="poly_quad", kf_params=[4.])]

    def loss(x, fft):
        return jnp.sum(potential(x, params, fft) ** 2)

    direct = jax.value_and_grad(loss)(cells, False)
    spectral = jax.value_and_grad(loss)(cells, True)
    for a, b in zip(direct, spectral):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


def test_3d_channel_weights_and_periodic_convolution():
    cells = np.random.default_rng(2).random((1, 2, 5, 6, 7), dtype=np.float32)
    weights = np.zeros((3, 2, 1), dtype=np.float32)
    weights[2, 0, 0] = 1
    expected = reference(cells[:, 0], weights)
    for fft in [False, True]:
        # The second channel has no outgoing kernels.
        value = potential(jnp.asarray(cells), [raw(weights)], fft)
        fields = core.weighted_mean(value, jnp.array([[1.], [2.]]))
        np.testing.assert_allclose(fields, np.stack([expected, expected], axis=1), atol=1e-6)
