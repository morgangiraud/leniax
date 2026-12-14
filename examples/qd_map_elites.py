"""Find stable patterns with a seeded MAP-Elites grid."""

from pathlib import Path

import hydra
from omegaconf import DictConfig

from leniax import qd, utils

CONFIG_PATH = str(Path(__file__).resolve().parents[1] / 'conf')


def run_search(cfg: DictConfig, algorithm: str) -> None:
    config = utils.get_container(cfg, CONFIG_PATH)
    config['algo']['algorithm'] = algorithm
    utils.set_log_level(config)
    key = utils.seed_everything(config['run_params']['seed'])
    domain = (0, config['run_params']['max_run_iter'])
    optimizer = qd.build_optimizer(config)
    evaluate = qd.build_eval_lenia_config_mem_optimized_fn(
        config, staged=config['algo'].get('staged', True), screening_steps=config['algo'].get('screening_steps', 144)
    )
    metrics = qd.run_qd_search(key, config, optimizer, domain, evaluate)
    qd.save_search_results(optimizer.archive, domain, metrics)
    if config['other'].get('render_bests', False):
        qd.render_best(optimizer.archive, 0.7 * domain[1])


@hydra.main(version_base='1.1', config_path=CONFIG_PATH, config_name='config_qd_cmame')
def run(cfg: DictConfig) -> None:
    run_search(cfg, 'map_elites')


if __name__ == '__main__':
    run()
