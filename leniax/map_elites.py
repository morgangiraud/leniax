"""MAP-Elites and the sparse organism grid shared by both search algorithms."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Discovery:
    """One independently viable organism from a proposed rule."""

    fitness: float
    features: list[float]
    metadata: dict


@dataclass(frozen=True)
class Feedback:
    """A rule's contributions in distinct archive bins, in proposal order."""

    new_bins: int
    improved_bins: int
    gain: float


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


class GridSearch(ABC):
    """Shared ask/tell lifecycle for searches on the same behavior grid."""

    algorithm: str

    def __init__(self, config: dict):
        algo = config['algo']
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

    def tell(self, results: list[list[Discovery]]) -> list[Feedback]:
        """Archive zero or more organisms per candidate and credit each rule once.

        Supply results in ask order. A failed candidate has an empty list. Only
        the best organism per rule and bin can earn credit, with ties going to
        the first observation. Candidates compete in proposal order.
        """
        if self._batch is None:
            raise RuntimeError("Request a batch before scoring it")
        if len(results) != len(self._batch):
            raise ValueError("Expected one list of discoveries per candidate")

        # Validate the whole generation before inserting any organism.
        candidates = [self._winners(row, items) for row, items in zip(self._batch, results, strict=True)]
        scores = []
        accepted = []
        feedback = []
        for winners in candidates:
            scores.append(max((e.fitness for e in winners), default=None))
            inserted = []
            new = 0
            gain = 0.
            for elite in winners:
                rank, delta = self.archive.add(elite)
                if rank:
                    inserted.append(elite)
                    new += int(rank == 2)
                    gain += delta
            accepted.append(inserted)
            feedback.append(Feedback(new, len(inserted) - new, gain))
        self._update(self._batch, scores, accepted, feedback)
        self._batch = None
        return feedback

    def _winners(self, genes: np.ndarray, items: list[Discovery]) -> list[Elite]:
        winners: dict[tuple[int, ...], Elite] = {}
        for item in items:
            index = self.archive.get_index(item.features)
            if not math.isfinite(item.fitness):
                raise ValueError("Fitness must be finite")
            if index not in winners or item.fitness > winners[index].fitness:
                winners[index] = Elite(genes.tolist(), float(item.fitness), list(map(float, item.features)), item.metadata)
        return list(winners.values())

    @abstractmethod
    def _sample(self, n: int) -> np.ndarray:
        """Generate the next batch from the current archive."""

    def _update(self, genes: np.ndarray, scores: list[float | None], accepted: list[list[Elite]], feedback: list[Feedback]) -> None:
        """Adapt any sampling distributions after the generation has been inserted."""


class MapElites(GridSearch):
    """Explore uniformly, then mutate parents sampled uniformly from occupied bins."""

    algorithm = 'map_elites'

    def _sample(self, n: int) -> np.ndarray:
        if not self.archive.elites:
            return self.rng.uniform(self.low, self.high, (n, self.dim))
        genes = np.asarray([e.solution for e in self.archive.elites.values()])
        parents = genes[self.rng.integers(len(genes), size=n)]
        return np.clip(parents + self.rng.normal(0, self.sigma, parents.shape), self.low, self.high)
