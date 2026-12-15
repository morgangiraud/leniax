"""Regression tests for history truncation, search budgets and shipped configurations."""

from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from leniax import discovery, helpers, initializations, organism_search, qd, runner, utils
from leniax.lenia import LeniaIndividual


ROOT = Path(__file__).resolve().parents[1]


def _compose(directory: Path, name: str) -> dict:
    with initialize_config_dir(config_dir=str(directory.resolve()), version_base='1.1'):
        return utils.get_container(compose(config_name=name), str(directory))


@pytest.mark.parametrize('with_jit', [False, True])
@pytest.mark.parametrize('initial_mass, expected', [(None, 4), (0., 0), (0.05, 1)])
def test_truncation_preserves_only_valid_frames(with_jit: bool, initial_mass: float | None, expected: int) -> None:
    config = _compose(ROOT / 'tests' / 'fixtures', 'orbium-test')
    config['run_params']['max_run_iter'] = 4
    if initial_mass is not None:
        # An isolated pixel below one decay step disappears on the first update.
        config['run_params']['init_cells'] = [[[initial_mass]]]
    cells, fields, potentials, stats = helpers.init_and_run(
        jax.random.PRNGKey(0), config, with_jit=with_jit, stat_trunc=True
    )
    assert stats['N'] == expected
    assert len(cells) == len(fields) == len(potentials) == expected
    assert all(values.shape == (expected,) for name, values in stats.items() if name != 'N')


@pytest.mark.parametrize('example', ['search_for_init', 'search_for_mutation'])
def test_search_counts_attempts_on_success_and_exhaustion(example: str) -> None:
    module = import_module(f'examples.{example}')
    config = _compose(Path(module.config_path), module.config_name)
    config['run_params'].update(max_run_iter=1, nb_init_search=2, nb_mut_search=2)
    search = getattr(helpers, example)
    key = jax.random.PRNGKey(0)
    best, attempts = search(key, config)
    assert attempts == 1
    assert best['N'] == 1

    failed = (jnp.zeros((1, 1, 1, 1, 1)), None, None, {'N': jnp.array([0])})
    with patch.object(runner, 'run_scan', return_value=failed) as simulate:
        best, attempts = search(key, config)
    assert attempts == simulate.call_count == 2
    assert best['N'] == 0


@pytest.mark.parametrize('path', sorted((ROOT / 'conf').glob('config_qd_cmame*.yaml')), ids=lambda p: p.stem)
def test_shipped_qd_config_generates_initial_states(path: Path, monkeypatch) -> None:
    config = _compose(path.parent, path.stem)
    family = qd._family(config)
    genes = np.full((1, len(config['genotype'])), .5)
    params = qd.decode_rules(config, genes, family)
    monkeypatch.setattr(discovery, 'observe', lambda worlds, *args, **kwargs: (None, worlds))
    cells = organism_search._observe(organism_search.DISCOVERY, params, np.array([0]), 42, family)
    assert cells.shape == (1, 32, config['world_params']['nb_channels'], 128, 128)
    assert np.isfinite(cells).all()
    assert np.any(cells > 0)


def test_memory_optimized_example_generates_initial_states() -> None:
    module = import_module('examples.search_for_init_mem_optimized')
    config = _compose(Path(module.config_path), module.config_name)
    config['run_params']['nb_init_search'] = 2
    individual = LeniaIndividual(config, jax.random.PRNGKey(0))
    _, (cells, *_) = initializations.prepare_batch([individual])
    assert cells.shape[:2] == (1, 2)
