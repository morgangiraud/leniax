"""Geometry, replay parity and descriptor selection for periodic shape signals."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from leniax import statistics
from leniax.shape import shape_signals


def test_disk_pair_and_bands_across_both_seams():
    y, x = np.indices((128, 128)) - 64
    disk = x**2 + y**2 <= 7**2
    pair = disk | np.roll(disk, 51, axis=1)
    shapes = np.asarray([disk, pair, x == y, x == -y, x == 0, y == 0], dtype=np.float32)
    images = np.concatenate((shapes, np.roll(shapes, (63, 61), axis=(1, 2))))
    expected = shape_signals(images, np)
    measured = jax.jit(lambda batch: shape_signals(batch, jnp))(jnp.asarray(images))
    for name, values in measured.items():
        np.testing.assert_allclose(values, expected[name], atol=1e-4)
        np.testing.assert_allclose(values[:6], values[6:], atol=1e-4)
    assert .97 < measured['compactness'][0] < 1.05
    assert measured['compactness'][1] < .2
    assert measured['anisotropy'][0] < .02
    assert np.all(measured['anisotropy'][2:6] > .99)


def test_degenerate_images_have_finite_bounded_signals():
    images = np.zeros((3, 32, 32), dtype=np.float32)
    images[1, 0, 1] = .5
    images[2] = 1
    values = shape_signals(jnp.asarray(images), jnp)
    np.testing.assert_allclose(values['anisotropy'], 0, atol=1e-5)
    np.testing.assert_allclose(values['compactness'], [0, 1.05, 1.05])


@pytest.mark.parametrize('requested', [(), ('compactness',), ('mass_speed', 'anisotropy'), ('mass_density', 'inertia')])
def test_descriptor_filter_preserves_legacy_carry_and_stopping_statistics(requested):
    cfg = {'R': 4, 'T': 10}, {'world_size': [16, 24]}
    rng = np.random.default_rng(5)
    cells = rng.random((3, 2, 16, 24), dtype=np.float32)
    args = cells, cells, cells, np.array([[0, 0], [5, 1], [-7, 3]], np.int32), np.zeros((2, 3)), np.arange(3, dtype=np.float32)
    full, *carry = statistics.build_compute_stats_fn(*cfg)(*args)
    selected, *next_carry = statistics.build_compute_stats_fn(*cfg, descriptors=requested)(*args)
    shape = shape_signals(cells.sum(axis=1), np)
    assert set(full) == {'mass', 'channel_mass', 'mass_volume', 'mass_density', 'mass_speed', 'inertia'}
    np.testing.assert_array_equal(carry[-1], args[-1])
    assert set(selected) == {'mass', 'channel_mass', 'mass_volume', *requested}
    for key, result in selected.items():
        expected = shape[key] if key in shape else full[key]
        np.testing.assert_allclose(result, expected, atol=1e-5)
    for original, filtered in zip(carry, next_carry):
        np.testing.assert_array_equal(original, filtered)


def test_unknown_descriptor_fails_before_simulation():
    with pytest.raises(ValueError, match='growth_volume.*Available'):
        statistics.build_compute_stats_fn({'R': 1, 'T': 10}, {'world_size': [4, 4]}, descriptors=['growth_volume'])


def test_shape_descriptors_require_two_spatial_dimensions():
    with pytest.raises(ValueError, match='2D'):
        statistics.build_compute_stats_fn({'R': 1, 'T': 10}, {'world_size': [4, 4, 4]}, descriptors=['compactness'])
