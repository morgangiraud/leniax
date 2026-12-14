"""Seeded MAP-Elites with a sparse grid and portable JSON archives."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import numpy as np


@dataclass
class Elite:
    solution: list[float]
    fitness: float
    features: list[float]
    metadata: dict


class GridArchive:
    """Keep the first highest-scoring individual in each behavior bin."""

    def __init__(self, config: dict):
        self.qd_config = config
        self.shape = tuple(config['grid']['shape'])
        bounds = np.asarray(config['grid']['features_domain'], dtype=float)
        if not self.shape or any(not isinstance(n, int) or n < 1 for n in self.shape):
            raise ValueError("Grid dimensions must be positive integers")
        if bounds.shape != (len(self.shape), 2) or not np.isfinite(bounds).all() or (bounds[:, 0] >= bounds[:, 1]).any():
            raise ValueError("Each grid dimension needs an increasing pair of finite bounds")
        self.lower_bounds, self.upper_bounds = bounds.T
        self.elites: dict[tuple[int, ...], Elite] = {}

    @property
    def coverage(self) -> float:
        return len(self.elites) / math.prod(self.shape)

    def get_index(self, features) -> tuple[int, ...]:
        values = np.asarray(features, dtype=float)
        if values.shape != self.lower_bounds.shape or not np.isfinite(values).all():
            raise ValueError("Expected one finite descriptor per grid dimension")
        scaled = (values - self.lower_bounds) / (self.upper_bounds - self.lower_bounds)
        return tuple(map(int, np.clip(scaled * self.shape, 0, np.asarray(self.shape) - 1)))

    def add(self, elite: Elite) -> None:
        index = self.get_index(elite.features)
        if not math.isfinite(elite.fitness):
            raise ValueError("Fitness must be finite")
        if index not in self.elites or elite.fitness > self.elites[index].fitness:
            self.elites[index] = elite

    def save(self, path) -> None:
        """Replace the last complete archive only after writing the new results."""
        path = Path(path)
        data = {'version': 1, 'config': self.qd_config, 'elites': [asdict(e) for e in self.elites.values()]}
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(data, allow_nan=False), encoding='utf-8')
        temp.replace(path)

    @classmethod
    def load(cls, path) -> 'GridArchive':
        if Path(path).suffix == '.p':
            raise ValueError("Legacy pickle archives require the previous Leniax version. Use a MAP-Elites JSON archive.")
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if data['version'] != 1:
            raise ValueError("Unknown MAP-Elites archive version")
        archive = cls(data['config'])
        for values in data['elites']:
            archive.add(Elite(**values))
        return archive


class MapElites:
    """Explore uniformly, then mutate parents sampled uniformly from occupied bins."""

    def __init__(self, config: dict):
        self.archive = GridArchive(config)
        self.rng = np.random.default_rng(config['run_params']['seed'])
        self.dim = len(config['genotype'])
        algo = config['algo']
        self.batch_size = algo['batch_size']
        self.low, self.high = algo['sampling_domain']
        self.sigma = algo['mut_sigma0']
        if self.dim < 1 or self.batch_size < 1 or not self.low < self.high or self.sigma < 0:
            raise ValueError("Invalid MAP-Elites search parameters")
        self._batch: np.ndarray | None = None

    def ask(self, size: int | None = None) -> np.ndarray:
        if self._batch is not None:
            raise RuntimeError("Score the previous batch before requesting another")
        n = self.batch_size if size is None else size
        if n < 1:
            raise ValueError("Batch size must be positive")
        if not self.archive.elites:
            self._batch = self.rng.uniform(self.low, self.high, (n, self.dim))
        else:
            genes = np.asarray([e.solution for e in self.archive.elites.values()])
            parents = genes[self.rng.integers(len(genes), size=n)]
            self._batch = np.clip(parents + self.rng.normal(0, self.sigma, parents.shape), self.low, self.high)
        return self._batch

    def tell(self, fitness, features, metadata) -> None:
        if self._batch is None:
            raise RuntimeError("Request a batch before scoring it")
        if not len(self._batch) == len(fitness) == len(features) == len(metadata):
            raise ValueError("Every candidate needs a fitness, descriptor vector and metadata")
        for genes, score, values, config in zip(self._batch, fitness, features, metadata):
            self.archive.add(Elite(genes.tolist(), float(score), list(map(float, values)), config))
        self._batch = None
