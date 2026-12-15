"""Exercise the same multi-organism optimizers on the two-dimensional Rastrigin function."""

from dataclasses import asdict
import json
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
import numpy as np
from omegaconf import DictConfig

from leniax import qd, utils
from leniax.map_elites import Discovery

CONFIG_PATH = str(Path(__file__).resolve().parents[1] / 'conf')


def search(config: dict) -> dict:
    """Every proposed point yields one observation with fitness equal to minus the loss."""
    budget = config['algo']['budget']
    if budget < 1 or len(config['genotype']) != 2:
        raise ValueError('Rastrigin requires a positive budget and two genes')
    grid = dict(shape=config['grid']['shape'], features_domain=[[-4, 4], [-4, 4]])
    optimizer = qd.build_optimizer({**config, 'grid': grid})
    generations = []
    for start in range(0, budget, optimizer.batch_size):
        genes = optimizer.ask(min(optimizer.batch_size, budget - start))
        points = 8 * genes - 4
        losses = np.sum(points**2 + 10 * (1 - np.cos(2 * np.pi * points)), axis=1)
        optimizer.tell([[Discovery(-float(loss), point.tolist(), {})] for point, loss in zip(points, losses, strict=True)])
        archive = optimizer.archive
        generations.append(dict(evaluations=start + len(genes), archive_bins=len(archive.elites),
                                best_fitness=max(e.fitness for e in archive.elites.values())))
    return dict(algorithm=optimizer.algorithm, generations=generations,
                elites=[asdict(elite) for elite in archive.elites.values()])


@hydra.main(version_base='1.3', config_path=CONFIG_PATH, config_name='config_qd_cmame')
def run(cfg: DictConfig) -> None:
    results = search(utils.get_container(cfg, CONFIG_PATH))
    path = Path(HydraConfig.get().runtime.output_dir) / 'rastrigin.json'
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(path)


if __name__ == '__main__':
    run()
