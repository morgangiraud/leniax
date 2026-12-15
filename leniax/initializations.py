import math
import jax
import jax.numpy as jnp
from typing import List, Dict, Callable, Tuple

from .loader import make_array_compressible
from .perlin import generate_perlin_noise_2d


def random_uniform(rng_key: jax.Array, nb_init: int, world_size: List[int], R: float,
                   gf_params: List) -> Tuple[jax.Array, jnp.ndarray]:
    """Random uniform initial state

    Args:
        rng_key: JAX PRNG key.
        nb_init: Number of initializations
        world_size: World size in pixels along each dimensions
        R: Kernels world radius
        gf_params: Growth_function parameters

    Returns:
        The new rng_key and initial states
    """
    rng_key, subkey = jax.random.split(rng_key)

    rand_shape = [nb_init, 1] + world_size
    maxvals = jnp.linspace(0.4, 1., nb_init)[:, jnp.newaxis, jnp.newaxis, jnp.newaxis]
    cells = jax.random.uniform(subkey, rand_shape, minval=0, maxval=maxvals)

    cells = make_array_compressible(cells)

    return rng_key, cells


def perlin(
    rng_key: jax.Array,
    nb_init: int,
    world_size: List[int],
    R: float,
    gf_params: List,
) -> Tuple[jax.Array, jnp.ndarray]:
    """Perlin noise initial state

    Args:
        rng_key: JAX PRNG key.
        nb_init: Number of initializations
        world_size: World size in pixels along each dimensions
        R: Kernels world radius
        K_params: Kernel parameters
        gf_params: Growth_function parameters

    Returns:
        The new rng_key and initial states
    """
    scaling = jnp.asarray(_perlin_scales(nb_init, gf_params[0]), dtype=jnp.float32)
    return _perlin(rng_key, nb_init, world_size, R, scaling)


def _perlin_scales(nb_init, low):
    # Keep the historical Python arithmetic. Rounding to float32 before
    # interpolation can change the quantized cells used to replay a search.
    high = min(1, 3 * low)
    return [low + i / nb_init * (high - low) for i in range(nb_init)]


def _perlin(rng_key, nb_init, world_size, R, scaling):
    kernel_radius = math.ceil(R)
    res = [max(1, world_size[0] // (kernel_radius * 3)), max(1, world_size[1] // (kernel_radius * 2))]

    rng_key, subkey = jax.random.split(rng_key)
    angles_shape = [nb_init] + res
    angles = 2 * jnp.pi * jax.random.uniform(subkey, shape=angles_shape)  # [nb_init, H_res, W_res]

    # Why tuple here? -> List are non-hashable which breaks jit function
    cells = generate_perlin_noise_2d(angles, tuple(world_size), tuple(res), nb_init)

    cells -= cells.min(axis=(1, 2), keepdims=True)
    cells /= cells.max(axis=(1, 2), keepdims=True)
    cells *= scaling[:, None, None]
    init_cells = cells[:, jnp.newaxis, ...]

    init_cells = make_array_compressible(init_cells)

    return rng_key, init_cells


def cropped_perlin(
    rng_key: jax.Array,
    nb_init: int,
    world_size: List[int],
    R: float,
    gf_params: List,
) -> Tuple[jax.Array, jnp.ndarray]:
    """Cropped Perlin noise initial state

    Args:
        rng_key: JAX PRNG key.
        nb_init: Number of initializations
        world_size: World size in pixels along each dimensions
        R: Kernels world radius
        gf_params: Growth_function parameters

    Returns:
        The new rng_key and initial states
    """
    rng_key, init_cells = perlin(rng_key, nb_init, world_size, R, gf_params)
    return rng_key, _crop(init_cells, world_size, R)


def _crop(init_cells, world_size, R):
    kernel_radius = math.ceil(R)
    size = kernel_radius * 2
    # Retain the historical source patch on 128x128 grids, including for archive replay.
    height, width = (min(size, extent) for extent in world_size)
    y, x = min(24, world_size[0] - height), min(24, world_size[1] - width)
    patch = init_cells[..., y:y + height, x:x + width]
    top, left = (world_size[0] - height) // 2, (world_size[1] - width) // 2
    init_cells = jnp.zeros_like(init_cells).at[..., top:top + height, left:left + width].set(patch)

    return make_array_compressible(init_cells)


def initialize_batch(
    initialize: Callable,
    keys: jax.Array,
    nb_init: int,
    world_size: List[int],
    R: float,
    gf_params: List[List],
) -> Tuple[jax.Array, jax.Array]:
    """Generate [candidates, nb_init, 1, H, W] cells from independent Threefry keys."""
    if initialize is random_uniform:
        return jax.vmap(lambda key: random_uniform(key, nb_init, world_size, R, []))(keys)
    if initialize not in (perlin, cropped_perlin):
        raise ValueError("Batch initialization requires a built-in initializer")

    scales = jnp.asarray([_perlin_scales(nb_init, params[0]) for params in gf_params], dtype=jnp.float32)
    keys, cells = jax.vmap(lambda key, scale: _perlin(key, nb_init, world_size, R, scale))(keys, scales)
    if initialize is cropped_perlin:
        cells = _crop(cells, world_size, R)
    return keys, cells


register: Dict[str, Callable] = {
    'random_uniform': random_uniform,
    'perlin': perlin,
    'cropped_perlin': cropped_perlin,
}


def prepare_batch(individuals, fft=True):
    """Build simulator inputs for run_scan_mem_optimized on fixed configurations."""
    from .kernels import get_kernels_and_mapping

    batches = []
    for individual in individuals:
        config = individual.get_config()
        world = config['world_params']
        channels = world['nb_channels']
        shape = config['render_params']['world_size']
        starts = config['run_params']['nb_init_search']
        initialize = register[config['algo']['init_slug']]
        key, cells = initialize(individual.rng_key, starts * channels, shape, world['R'], config['kernels_params'][0]['gf_params'])
        kernel, mapping = get_kernels_and_mapping(config['kernels_params'], shape, channels, world['R'], fft)
        batches.append((cells.reshape(starts, channels, *shape), kernel, mapping.get_gf_params(),
                        mapping.get_kernels_weight_per_channel(), jnp.asarray(world['T'])))
    return key, tuple(jnp.stack(group) for group in zip(*batches, strict=True))
