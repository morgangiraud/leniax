import jax
import jax.numpy as jnp
import numpy as np
import pytest

from leniax.training import adam_step, init_adam, load_checkpoint, log_loss, save_checkpoint


@pytest.mark.parametrize('decay', [0., 1e-4])
def test_adam_matches_bias_corrected_moments_and_decoupled_decay(decay):
    expected = np.array([0.5, -0.25])
    params = {'w': jnp.array(expected)}
    state = init_adam(params)
    first = second = np.zeros(2)
    for i, grad in enumerate([[2., -1.], [0., 3.], [-7., 0.]], 1):
        lr = 0.1 if i == 1 else 0.01
        first = 0.9 * first + 0.1 * np.array(grad)
        second = 0.999 * second + 0.001 * np.square(grad)
        direction = first / (1 - 0.9**i) / (np.sqrt(second / (1 - 0.999**i)) + 1e-8)
        expected -= lr * (direction + decay * expected)
        params, state = adam_step(params, {'w': jnp.array(grad)}, state, lr, weight_decay=decay)
        assert int(state.step) == i
        np.testing.assert_allclose(params['w'], expected, atol=1e-6)


def test_npz_checkpoint_restores_next_update_and_keeps_last_two(tmp_path):
    params = {'K': jnp.ones((3, 3)), 'b': jnp.zeros(3)}
    grads = jax.tree.map(jnp.ones_like, params)
    state = init_adam(params)
    for step in range(3):
        params, state = adam_step(params, grads, state, 0.1)
        saved = save_checkpoint(tmp_path, params, state)
        log_loss(tmp_path, step, step / 2)

    assert sorted(p.name for p in tmp_path.glob('*.npz')) == ['checkpoint_00000002.npz', 'checkpoint_00000003.npz']
    assert (tmp_path / 'train/loss.csv').read_text().splitlines() == ['step,loss', '0,0.0', '1,0.5', '2,1.0']
    loaded, moments = load_checkpoint(saved)
    restored = adam_step(loaded, grads, moments, 0.1)
    expected = adam_step(params, grads, state, 0.1)
    jax.tree.map(np.testing.assert_array_equal, restored, expected)
