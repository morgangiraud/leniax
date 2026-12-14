"""Compare compact real spectra with the original complex FFT backend."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from leniax import helpers, kernels


@pytest.mark.parametrize("world", [(8, 9), (9, 8), (5, 6, 7)])
@pytest.mark.parametrize("channel_first", [True, False])
def test_real_fft_grouped_convolution(world, channel_first):
    rng = np.random.default_rng(1)
    cells = jnp.asarray(rng.random((2, 2, *world), dtype=np.float32))
    if not channel_first:
        cells = jnp.moveaxis(cells, 1, -1)
    # Unequal filter counts force the padded kernel lane to be discarded.
    params = [
        dict(c_in=c, c_out=c, h=1, k_slug="raw", k_params=[rng.random((2,) * len(world))],
             kf_slug="", kf_params=[], gf_slug="identity", gf_params=[])
        for c in [1, 0, 1]
    ]

    def convolve(fft):
        K, mapping = kernels.get_kernels_and_mapping(params, list(world), 2, R=2, fft=fft)
        if fft == 'real':
            assert K.shape == (1, 2, 2, *world[:-1], world[-1] // 2 + 1)
        if not channel_first:
            K = jnp.moveaxis(K, (1, 2), (-2, -1))
        fn = helpers.build_get_potential_fn(K.shape, mapping.true_channels, fft, channel_first)
        return fn(cells, K)

    np.testing.assert_allclose(convolve('real'), convolve(True), rtol=1e-6, atol=1e-6)


def test_real_fft_input_gradient_on_odd_grid():
    cells = jax.random.uniform(jax.random.PRNGKey(0), (1, 1, 8, 9))
    params = [dict(c_in=0, c_out=0, h=1, k_slug="circle_2d", k_params=[1., [1.]],
                   kf_slug="poly_quad", kf_params=[4.], gf_slug="identity", gf_params=[])]

    def gradient(fft):
        K, mapping = kernels.get_kernels_and_mapping(params, [8, 9], 1, R=2, fft=fft)
        fn = helpers.build_get_potential_fn(K.shape, mapping.true_channels, fft)
        return jax.grad(lambda x: jnp.sum(fn(x, K) ** 2))(cells)

    np.testing.assert_allclose(gradient('real'), gradient(True), rtol=1e-6, atol=1e-6)
