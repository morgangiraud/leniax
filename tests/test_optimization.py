import jax
import jax.numpy as jnp
import numpy as np
import pytest

from examples.optimization import train_step, training_batches
from leniax.training import init_adam


def test_batches_preserve_trajectories_and_repeat_with_seed():
    states = jnp.arange(12).reshape(4, 3, 1, 1, 1)
    batches = list(training_batches(states, seed=7, repeats=2, batch_size=5))
    inputs, targets = (np.concatenate(parts).ravel() for parts in zip(*batches))
    assert [len(batch) for batch, _ in batches] == [5, 5, 5, 3]
    np.testing.assert_array_equal(np.sort(inputs), np.repeat(np.arange(9), 2))
    np.testing.assert_array_equal(targets, inputs + 3)
    replay = list(training_batches(states, seed=7, repeats=2, batch_size=5))
    for (x, y), (x2, y2) in zip(batches, replay):
        np.testing.assert_array_equal(x, x2)
        np.testing.assert_array_equal(y, y2)


def test_batches_need_a_transition():
    with pytest.raises(ValueError, match='two frames'):
        next(training_batches(jnp.zeros((1, 3, 1, 1, 1)), seed=7))


def test_train_step_reduces_one_step_error():
    def predict(key, cells, kernel):
        return cells * kernel

    params = {'K': jnp.zeros((1, 1, 1, 1))}
    inputs = jnp.ones((2, 1, 2, 2))
    targets = inputs * 0.5
    key = jax.random.PRNGKey(7)
    params, state, loss, gradient = train_step(predict, params, init_adam(params), key, inputs, targets)
    np.testing.assert_allclose(loss, 0.5)
    np.testing.assert_allclose(gradient, -1.)
    _, _, next_loss, _ = train_step(predict, params, state, key, inputs, targets)
    assert next_loss < loss
