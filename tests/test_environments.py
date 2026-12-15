import jax
import jax.numpy as jnp
import numpy as np
import pytest

from leniax import environments as env, initializations, loader


LAYOUTS = [((128, 128), 32), ((256, 256), 8), ((512, 512), 2), ((512, 1024), 1)]


def test_lattice_and_equal_area():
    for shape, starts in LAYOUTS:
        assert starts * np.prod(shape) == 524288
        for spacing in (1, 2, 4):
            expected = tuple(round(extent / (13 * spacing)) for extent in shape)
            for recipe in ("full", "envelope", "patches"):
                assert env.lattice(shape, recipe, spacing) == expected
    assert env.lattice((512, 1024), "pilot", None) == (13, 39)
    with pytest.raises(ValueError):
        env.lattice((128, 128), "pilot", 1)
    with pytest.raises(ValueError):
        env.lattice((128, 128), "full", None)


def test_full_field_and_local_schedules_balance_each_cohort():
    indices = jnp.arange(512)
    choices = jnp.stack([env._choice(indices, seed) for seed in range(501, 509)])
    np.testing.assert_array_equal(np.sort(choices, axis=0), np.tile(np.arange(8)[:, None], (1, 512)))
    np.testing.assert_array_equal(choices[1], (choices[0] + 3) % 8)
    for shape, starts in LAYOUTS:
        schedule = jax.vmap(lambda choice: env._schedule(choice, starts))(choices[0])
        keys = jax.random.split(jax.random.PRNGKey(90), 512)
        local = jax.vmap(lambda k, c: env._local_gains(k, jnp.arange(8), c, starts, shape, 13))(keys, choices[0])
        for gains in (schedule, local):
            for cohort in np.split(np.asarray(gains), 2):
                np.testing.assert_array_equal(np.bincount(cohort.ravel()), np.full(8, cohort.size // 8))
        if starts == 2:
            np.testing.assert_array_equal(schedule[:, 1] - schedule[:, 0], np.full(512, 4))


def test_pilot_uses_original_per_world_normalization_and_eight_mean_gains():
    params = jnp.array([[0.25, 0.01], [0.5, 0.02]])
    actual = env.generate(params, jnp.array([7, 279]), 501, (128, 128), 8, "pilot", None)
    for i, index in enumerate([7, 279]):
        levels = np.mean(np.reshape(initializations._perlin_scales(32, float(params[i, 0])), (8, 4)), axis=1)
        key = jax.random.fold_in(jax.random.PRNGKey(501), index)
        _, expected = initializations._perlin(key, 8, [128, 128], 13, jnp.asarray(levels, jnp.float32))
        # Fused operations can move a pixel into an adjacent quantization bin.
        np.testing.assert_allclose(actual[i], expected, atol=1 / (loader.NB_CHARS**2 - 1) + 1e-7)


@pytest.mark.parametrize("spacing", [1, 2, 4])
def test_fixed_noise_normalization_on_independent_fields(spacing):
    shape = (256, 256)
    params = jnp.array([[0.25, 0.01], [0.50, 0.04]])
    starts = 8
    actual = env.generate(params, jnp.array([11, 284]), 503, shape, starts, "full", spacing)
    assert actual.dtype == jnp.float32 and actual.shape == (2, starts, 1, *shape)
    levels = np.array([initializations._perlin_scales(32, float(m)) for m in params[:, 0]]).reshape(2, 8, 4).mean(-1)
    field = np.asarray(actual)[:, :, 0] / levels[:, :, None, None]
    assert 0 <= field.min() <= field.max() <= 1.000001
    assert abs(field.mean() - 0.5) < 0.01
    assert 0.16 < field.std() < 0.24
    # Perlin noise is zero at a lattice node before applying fixed quantile bounds.
    lo, hi = env._BOUNDS[spacing]
    np.testing.assert_allclose(field[:, :, 0, 0], -lo / (hi - lo), atol=1e-6)


def test_matched_texture_and_rebatching():
    # m=1 makes every gain one so the shared field is visible directly.
    params = jnp.ones((2, 2))
    indices = jnp.array([5, 261])
    shape = (512, 1024)
    full = env.generate(params, indices, 501, shape, 1, "full", 2)
    envelope = env.generate(params, indices, 501, shape, 1, "envelope", 2)
    patches = env.generate(params, indices, 501, shape, 1, "patches", 2)
    np.testing.assert_allclose(full, envelope, atol=1e-6)
    np.testing.assert_allclose(full[..., :12, :12], patches[..., :12, :12], atol=1e-6)
    assert np.all(patches <= full + 1e-6)
    assert 0.3 < np.mean(np.asarray(patches) > 0) < 0.6
    assert not np.array_equal(full[0], full[1])
    replay = env.generate(params[1:], indices[1:], 501, shape, 1, "patches", 2)
    np.testing.assert_allclose(patches[1:], replay, atol=1e-6)


@pytest.mark.parametrize("gradients", [True, False])
def test_nondivisible_lattice_repeats_smoothly_across_both_seams(gradients):
    nodes = jnp.arange(35).reshape(1, 5, 7) / 7
    single = env._interpolate((43, 65), nodes, gradients=gradients)
    repeated = env._interpolate((86, 130), jnp.tile(nodes, (1, 2, 2)), gradients=gradients)
    np.testing.assert_allclose(repeated, np.tile(single, (1, 2, 2)), atol=1e-5)


def test_periodic_patch_and_cosine_taper():
    gains = jnp.zeros((1, 2, 3)).at[0, 0, 0].set(0.8)
    jitter = jnp.zeros((2, 1, 2, 3)).at[:, 0, 0, 0].set(jnp.array([-1., 1.]))
    shape = (64, 96)
    result = env._patches(shape, gains, jitter, radius=4)[0]
    y, x = np.indices(shape)
    dy = (y + 1 + 32) % 64 - 32
    dx = (x - 1 + 48) % 96 - 48
    t = np.clip((np.hypot(dy, dx) - 8) / 4, 0, 1)
    np.testing.assert_allclose(result, 0.4 * (1 + np.cos(np.pi * t)), atol=1e-6)


@pytest.mark.parametrize("schedule,weights", [
    ("uniform", [2] * 8),
    ("low", [4, 4, 2, 2, 1, 1, 1, 1]),
    ("extremes", [3, 3, 1, 1, 1, 1, 3, 3]),
])
def test_gain_allocation_by_cohort_and_seed(schedule, weights):
    indices = jnp.arange(512)
    choices = env._choice(indices, 601)
    for starts in (1, 2, 8, 16, 32):
        assign = jax.vmap(lambda choice: env._schedule(choice, starts, schedule))
        gains = np.asarray(assign(env._choice(indices, 601, 16) if starts == 1 else choices))
        for cohort in np.split(gains, 2):
            np.testing.assert_array_equal(np.bincount(cohort.ravel()), np.array(weights) * (cohort.size // 16))
        if starts < 8:
            continue
        if starts == 8:
            gains = np.concatenate([gains, assign(env._choice(indices, 602))], axis=1)
        expected = np.repeat(np.arange(8), np.array(weights) * (gains.shape[1] // 16))
        np.testing.assert_array_equal(np.sort(gains), np.broadcast_to(expected, gains.shape))

    keys = jax.random.split(jax.random.PRNGKey(2), 512)
    local = jax.vmap(lambda k, c: env._local_gains(k, jnp.arange(8), c, 1, (512, 1024), 13, schedule))(keys, choices)
    assert local.shape == (512, 1, 5, 10)
    for cohort in np.split(np.asarray(local), 2):
        np.testing.assert_array_equal(np.bincount(cohort.ravel()), np.array(weights) * (cohort.size // 16))


def test_gain_schedules_reuse_noise_and_patch_geometry():
    indices = jnp.array([9, 375])
    params = jnp.array([[.23, .03], [.45, .01]])
    for initializer, shape, starts in [("full", (128, 128), 8), ("patches", (512, 1024), 1)]:
        args = (601, shape, starts, initializer, 2)
        original = env.generate(params, indices, *args)
        np.testing.assert_array_equal(original, env.generate(params, indices, *args, schedule="uniform"))
        for schedule in ("low", "extremes"):
            weighted = env.generate(params, indices, *args, schedule=schedule)
            assert not np.array_equal(original, weighted)
            np.testing.assert_array_equal(original > 0, weighted > 0)
            replay = env.generate(params[1:], indices[1:], *args, schedule=schedule)
            np.testing.assert_allclose(weighted[1:], replay, atol=1e-6)
            if initializer == "full":
                scaled = weighted * (original[..., :1, :1] / weighted[..., :1, :1])
                np.testing.assert_allclose(original, scaled, atol=1e-6)


def test_pilot_has_fixed_schedule():
    with pytest.raises(ValueError):
        env.generate(jnp.ones((1, 2)), jnp.array([1]), 601, (128, 128), 32, "pilot", None, schedule="low")
