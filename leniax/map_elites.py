"""MAP-Elites and the sparse behavior grid shared by both search algorithms."""

from abc import ABC, abstractmethod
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
        self.algorithm = config.get('algo', {}).get('algorithm', 'map_elites')
        self.elites: dict[tuple[int, ...], Elite] = {}

    @property
    def coverage(self) -> float:
        return len(self.elites) / math.prod(self.shape)

    def get_index(self, features) -> tuple[int, ...]:
        values = np.asarray(features, dtype=float)
        if values.shape != self.lower_bounds.shape or not np.isfinite(values).all():
            raise ValueError("Expected one finite descriptor per grid dimension")
        # The original CMA-ME experiments nudged boundary values into the upper
        # bin. Keep this specific to those searches, including when reloading JSON.
        if self.algorithm == 'cma_me':
            values = np.minimum(values + 1e-6, self.upper_bounds - 1e-6)
        scaled = (values - self.lower_bounds) / (self.upper_bounds - self.lower_bounds)
        return tuple(map(int, np.clip(scaled * self.shape, 0, np.asarray(self.shape) - 1)))

    def add(self, elite: Elite) -> tuple[int, float]:
        """Return insertion rank (new 2, improved 1, rejected 0) and fitness gain."""
        index = self.get_index(elite.features)
        if not math.isfinite(elite.fitness):
            raise ValueError("Fitness must be finite")
        previous = self.elites.get(index)
        if previous is None:
            self.elites[index] = elite
            return 2, elite.fitness
        gain = elite.fitness - previous.fitness
        if gain > 0:
            self.elites[index] = elite
            return 1, gain
        return 0, gain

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
            raise ValueError("Legacy pickle archives require the previous Leniax version. Use a JSON grid archive.")
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if data['version'] != 1:
            raise ValueError("Unknown grid archive version")
        archive = cls(data['config'])
        for values in data['elites']:
            archive.add(Elite(**values))
        return archive


class GridSearch(ABC):
    """Shared ask/tell lifecycle for searches on the same behavior grid."""

    algorithm: str

    def __init__(self, config: dict):
        algo = config['algo']
        # Record the actual strategy, including when a caller directly constructs it.
        if algo.get('algorithm', 'map_elites') != self.algorithm:
            config = {**config, 'algo': {**algo, 'algorithm': self.algorithm}}
        self.archive = GridArchive(config)
        self.rng = np.random.default_rng(config['run_params']['seed'])
        self.dim = len(config['genotype'])
        self.batch_size = algo['batch_size']
        self.low, self.high = algo['sampling_domain']
        self.sigma = algo['mut_sigma0']
        if self.dim < 1 or not isinstance(self.batch_size, int) or self.batch_size < 1:
            raise ValueError("Search requires a nonempty genotype and a positive batch size")
        if not np.isfinite([self.low, self.high, self.sigma]).all() or self.low >= self.high or self.sigma < 0:
            raise ValueError("Invalid sampling domain or mutation scale")
        self._batch: np.ndarray | None = None

    def ask(self, size: int | None = None) -> np.ndarray:
        """Sample a batch of gene vectors. Supply a smaller size for a partial generation."""
        if self._batch is not None:
            raise RuntimeError("Score the previous batch before requesting another")
        n = self.batch_size if size is None else size
        if not isinstance(n, int) or n < 1:
            raise ValueError("Batch size must be positive")
        self._batch = self._sample(n)
        return self._batch

    def tell(self, fitness, features, metadata) -> None:
        """Score the pending batch in sampling order with one replay configuration per candidate."""
        if self._batch is None:
            raise RuntimeError("Request a batch before scoring it")
        if not len(self._batch) == len(fitness) == len(features) == len(metadata):
            raise ValueError("Every candidate needs a fitness, descriptor vector and metadata")
        scores = np.asarray(fitness, dtype=float)
        descriptors = np.asarray(features, dtype=float)
        if scores.shape != (len(self._batch),) or not np.isfinite(scores).all():
            raise ValueError("Each candidate needs a finite fitness")
        if descriptors.shape != (len(self._batch), len(self.archive.shape)) or not np.isfinite(descriptors).all():
            raise ValueError("Each candidate needs one finite descriptor per grid dimension")
        self._update(self._batch, scores, descriptors, metadata)
        self._batch = None

    @abstractmethod
    def _sample(self, n: int) -> np.ndarray:
        """Generate the next batch from the current archive."""

    @abstractmethod
    def _update(self, genes, scores, descriptors, metadata):
        """Insert scored candidates and update any sampling distributions."""

    def _insert(self, genes, scores, descriptors, metadata):
        return [
            self.archive.add(Elite(row.tolist(), float(score), values.tolist(), config))
            for row, score, values, config in zip(genes, scores, descriptors, metadata)
        ]


class MapElites(GridSearch):
    """Explore uniformly, then mutate parents sampled uniformly from occupied bins."""

    algorithm = 'map_elites'

    def _sample(self, n: int) -> np.ndarray:
        if not self.archive.elites:
            return self.rng.uniform(self.low, self.high, (n, self.dim))
        genes = np.asarray([e.solution for e in self.archive.elites.values()])
        parents = genes[self.rng.integers(len(genes), size=n)]
        return np.clip(parents + self.rng.normal(0, self.sigma, parents.shape), self.low, self.high)

    def _update(self, genes, scores, descriptors, metadata):
        self._insert(genes, scores, descriptors, metadata)
