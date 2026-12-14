"""Compare both search evaluators on the same seeded populations and real Lenia rules."""

from pathlib import Path

import jax
import numpy as np
from hydra import compose, initialize_config_dir

from leniax import qd, utils
from leniax.lenia import LeniaIndividual


def _compare_evaluators(name: str, archive: str, genes: list[list[float]], fitness_coef: float = 1.) -> list[LeniaIndividual]:
    directory = str(Path(__file__).resolve().parents[1] / 'conf')
    with initialize_config_dir(config_dir=directory, version_base='1.3'):
        config = utils.get_container(compose(config_name=name, overrides=[f'archive={archive}']), directory)
    config['render_params']['world_size'] = [64, 64]
    config['run_params'].update(nb_init_search=4, max_run_iter=80)

    def evaluate(staged: bool) -> list[LeniaIndividual]:
        # Evaluators mutate individuals in place, so each run needs fresh inputs.
        population = [LeniaIndividual(config, jax.random.PRNGKey(i), params.copy()) for i, params in enumerate(genes)]
        evaluator = qd.build_eval_lenia_config_mem_optimized_fn(
            config, fitness_coef=fitness_coef, staged=staged, screening_steps=20
        )
        return evaluator(population)

    reference = evaluate(False)
    staged = evaluate(True)
    assert len(staged) == len(reference) == len(genes)
    for i, (actual, expected) in enumerate(zip(staged, reference)):
        assert actual.fitness == expected.fitness
        assert np.isfinite(actual.features).all()
        np.testing.assert_allclose(actual.features, expected.features, rtol=1e-5, atol=1e-6)
        metadata = actual.get_config()
        assert metadata == expected.get_config()
        assert metadata['algo']['init_rng_key'] == jax.random.PRNGKey(i).tolist()
        assert metadata['algo']['best_init_idxs'] == expected.qd_config['algo']['best_init_idxs']
    return staged


def test_staged_search_preserves_ties_and_descriptors_with_variable_time_steps() -> None:
    # Only the middle candidate has starts that survive screening. Its speed
    # descriptor must use T=20 when replayed, while the first candidate uses T=2.
    results = _compare_evaluators(
        'config_qd_cmame_with_T', 'legacy', [[0., 0.65, 0.05], [1., 0.14, 0.15], [0.2, 0.9, 0.03]], fitness_coef=-1.25
    )
    assert [ind.fitness / -1.25 >= 20 for ind in results] == [False, True, False]
    assert results[0].qd_config['algo']['best_init_idxs'] == [1, 2, 3]


def test_staged_search_preserves_v2_genotype_descriptors() -> None:
    results = _compare_evaluators('config_qd_cmame_v2', 'parameters', [[0.2, 0.3], [0.8, 0.1]])
    np.testing.assert_allclose([ind.features for ind in results], [[0.18, 0.03], [0.42, 0.01]])
    assert results[1].qd_config['algo']['best_init_idxs'] == [0, 1, 2, 3]
