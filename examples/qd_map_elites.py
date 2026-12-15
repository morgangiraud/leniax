"""Evolve Lenia rules from independently viable organisms with MAP-Elites."""

import logging
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from leniax import qd, utils

CONFIG_PATH = str(Path(__file__).resolve().parents[1] / 'conf')


def run_search(cfg: DictConfig, algorithm: str) -> None:
    config = utils.get_container(cfg, CONFIG_PATH)
    algo = config['algo']
    algo['algorithm'] = algorithm
    utils.set_log_level(config)
    devices = qd.search_devices(algo.get('device', 'auto'), algo.get('devices', 1))
    logging.info('Discovery on %s', devices)
    output = Path(HydraConfig.get().runtime.output_dir)
    qd.run_qd_search(config, output, devices=devices, workers=algo.get('workers', 0),
                     scratch=algo.get('scratch'), chunk_size=algo.get('chunk_size'), log_freq=algo.get('log_freq', 1))
    if config['other']['atlas']:
        from leniax.atlas import build_atlas
        build_atlas(output / 'discovery.json')


@hydra.main(version_base='1.3', config_path=CONFIG_PATH, config_name='config_qd_cmame')
def run(cfg: DictConfig) -> None:
    run_search(cfg, 'map_elites')


if __name__ == '__main__':
    run()
