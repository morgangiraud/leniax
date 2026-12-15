"""Exercise the configured search grid on the two-dimensional Rastrigin function."""

from functools import partial
from pathlib import Path

import hydra
from omegaconf import DictConfig

from leniax import qd, utils

CONFIG_PATH = str(Path(__file__).resolve().parents[1] / 'conf')


@hydra.main(version_base='1.1', config_path=CONFIG_PATH, config_name='config_qd_cmame')
def run(cfg: DictConfig) -> None:
    config = utils.get_container(cfg, CONFIG_PATH)
    config['grid'].pop('signal_bounds', None)
    config['grid']['features_domain'] = [[-4, 4], [-4, 4]]
    key = utils.seed_everything(config['run_params']['seed'])
    domain = (-65, 0)
    optimizer = qd.build_optimizer(config)
    evaluate = partial(qd.eval_debug, fitness_coef=-1.)
    metrics = qd.run_qd_search(key, config, optimizer, domain, evaluate, n_workers=0)
    qd.save_search_results(optimizer.archive, metrics)


if __name__ == '__main__':
    run()
