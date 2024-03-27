import os
import unittest
import numpy as np

from leniax import kernels as leniax_kernels

cfd = os.path.dirname(os.path.realpath(__file__))
fixture_dir = os.path.join(cfd, "fixtures")


class TestKernels(unittest.TestCase):
    def test_circle_2d(self):
        R = 5.0
        k_params = [1.0, [1.0]]
        kf_slug = "poly_quad"
        kf_params = [4]

        kernel = leniax_kernels.circle_2d(R, k_params, kf_slug, kf_params)

        np.testing.assert_array_equal(kernel.shape, [1, 10, 10])
