"""Evolve Lenia rules from independently viable organisms with CMA-ME."""

import hydra
from omegaconf import DictConfig

if __package__:
    from .qd_map_elites import CONFIG_PATH, run_search
else:
    from qd_map_elites import CONFIG_PATH, run_search


@hydra.main(version_base='1.3', config_path=CONFIG_PATH, config_name='config_qd_cmame')
def run(cfg: DictConfig) -> None:
    run_search(cfg, 'cma_me')


if __name__ == '__main__':
    run()
