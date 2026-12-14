"""Find stable patterns with a seeded MAP-Elites grid."""

import logging
import os
from pathlib import Path

import hydra
import jax
from omegaconf import DictConfig

from leniax import qd, utils

CONFIG_PATH = str(Path(__file__).resolve().parents[1] / 'conf')


def run_search(cfg: DictConfig, algorithm: str) -> None:
    config = utils.get_container(cfg, CONFIG_PATH)
    algo = config['algo']
    algo['algorithm'] = algorithm
    utils.set_log_level(config)
    devices = qd.search_devices(algo.get('device', 'auto'), algo.get('devices', 1))
    staged = algo.get('staged', True)
    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    parallel_cpu = staged and len(devices) == 1 and devices[0].platform == 'cpu'
    workers = algo.get('workers', min(available, 32) if parallel_cpu else 1)
    logging.info("Search devices %s, workers %s, candidate chunk size %s", devices, workers, algo.get('chunk_size', 'auto'))

    with jax.default_device(devices[0]):
        key = utils.seed_everything(config['run_params']['seed'])
        domain = (0, config['run_params']['max_run_iter'])
        optimizer = qd.build_optimizer(config)
        evaluate = qd.build_eval_lenia_config_mem_optimized_fn(
            config, fft=algo.get('fft', True), staged=staged, screening_steps=algo.get('screening_steps', 144),
            devices=devices, chunk_size=algo.get('chunk_size'), workers=workers,
        )
        metrics = qd.run_qd_search(key, config, optimizer, domain, evaluate, log_freq=algo.get('log_freq', 1))
        qd.save_search_results(optimizer.archive, domain, metrics)
        if config['other'].get('render_bests', False):
            qd.render_best(optimizer.archive, 0.7 * domain[1])


@hydra.main(version_base='1.1', config_path=CONFIG_PATH, config_name='config_qd_cmame')
def run(cfg: DictConfig) -> None:
    run_search(cfg, 'map_elites')


if __name__ == '__main__':
    run()
