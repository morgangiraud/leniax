import os
import unittest
import jax
import jax.numpy as jnp

from leniax import growth_functions as leniax_gf

cfd = os.path.dirname(os.path.realpath(__file__))
fixture_dir = os.path.join(cfd, 'fixtures')


class TestGrowthFunctions(unittest.TestCase):
    def test_jit(self):
        jitted_poly_quad4 = jax.jit(leniax_gf.poly_quad4)

        a = jnp.array([[
            [0., 0., 0., 0.],
            [0., 1., 0., 0.],
            [0., 1., 1., 0.],
            [0., 0., 0., 0.],
        ], [
            [0., 0., 0., 0.],
            [0., 0., 1., 1.],
            [0., 1., 0., 0.],
            [0., 0., 0., 0.],
        ]])
        params = jnp.array([.5, .1])

        compiled = jitted_poly_quad4.lower(params, a).compile()
        assert jnp.allclose(compiled(params, a), -1)
        assert jnp.allclose(compiled(params, a + 0.5), 1 - 2 * a)
