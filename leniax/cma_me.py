"""CMA-ME with rule-level feedback from independently viable organisms."""

import math

import numpy as np
from scipy.linalg.blas import dgemm, dgemv

from .map_elites import Elite, Feedback, GridSearch


def _rates(dim: int, parents: int):
    """Positive logarithmic recombination weights and CMA learning rates."""
    weights = np.array([math.log(parents + 0.5) - math.log(i) for i in range(1, parents + 1)])
    weights /= sum(weights)
    effective = sum(weights)**2 / sum(weights**2)
    cc = (4 + effective / dim) / (dim + 4 + 2 * effective / dim)
    cs = (effective + 2) / (dim + effective + 5)
    c1 = 2 / ((dim + 1.3)**2 + effective)
    cmu = min(1 - c1, 2 * (effective - 2 + 1 / effective) / ((dim + 2)**2 + effective))
    return weights, effective, cc, cs, c1, cmu


class _CMA:
    """One full-covariance distribution with cumulative step-size adaptation."""

    def __init__(self, center: np.ndarray, sigma: float, seed: int):
        self.rng = np.random.default_rng(seed)
        self.initial_sigma = sigma
        self.dim = len(center)
        self.reset(center)

    def reset(self, center):
        self.mean = np.array(center, dtype=float)
        self.sigma = self.initial_sigma
        self.pc = np.zeros(self.dim)
        self.ps = np.zeros(self.dim)
        self.cov = np.eye(self.dim)
        self.transform = self.whiten = np.eye(self.dim)
        self.variances = np.ones(self.dim)
        self.age = self.last_refresh = 0

    def sample(self, n, low, high):
        # Refresh the factorization only when the covariance has had time to change.
        *_, c1, cmu = _rates(self.dim, max(1, n // 2))
        if self.age - self.last_refresh > 0.5 / (self.dim * (c1 + cmu)):
            self.cov = np.maximum(self.cov, self.cov.T)
            values, basis = np.linalg.eigh(self.cov)
            self.variances = np.maximum(values, np.finfo(float).tiny)
            scales = np.sqrt(self.variances)
            self.transform = basis * scales
            inverse = (basis * (1 / scales)) @ basis.T
            self.whiten = np.maximum(inverse, inverse.T)
            self.last_refresh = self.age

        # Redraw entire rows, keeping the random stream and order of accepted rows.
        samples = np.empty((n, self.dim))
        pending = np.arange(n)
        for _ in range(256):
            noise = self.rng.normal(0., self.sigma, (len(pending), self.dim))
            # Match the historical BLAS operation order. Small rounding differences
            # can rotate nearly degenerate eigenspaces in later generations.
            if len(pending) == 1:
                shifts = dgemv(1., self.transform.T, noise[0], trans=True)[None]
            else:
                shifts = dgemm(1., noise.T, self.transform.T, trans_a=True)
            drawn = self.mean + shifts
            samples[pending] = drawn
            pending = pending[np.any((drawn < low) | (drawn > high), axis=1)]
            if not len(pending):
                break
        # A narrow domain or an extreme sigma must never hang a search.
        if len(pending):
            samples[pending] = np.clip(samples[pending], low, high)
        return samples

    def adapt(self, parents):
        """Update mean, evolution paths, covariance and step size from ranked parents."""
        self.age += 1
        d = self.dim
        weights, effective, cc, cs, c1, cmu = _rates(d, len(parents))
        offsets = parents - self.mean
        mean = sum(parents * weights[:, None])
        step = mean - self.mean
        self.mean = mean

        self.ps = (1 - cs) * self.ps + (np.sqrt(cs * (2 - cs) * effective) / self.sigma) * (self.whiten @ step)
        path_length = np.sum(self.ps**2) / d
        stable = path_length / (1 - (1 - cs)**(2 * self.age)) < 2 + 4 / (d + 1)
        self.pc = (1 - cc) * self.pc
        if stable:
            self.pc += np.sqrt(cc * (2 - cc) * effective) * step

        # For parity with Leniax's historical pyribs 0.4 search, pc uses the
        # unscaled displacement and the rank-one term applies c1 twice.
        decay = c1 if stable else c1 * (1 - cc * (2 - cc))
        rank_one = c1 * np.outer(self.pc, self.pc)
        rank_mu = np.einsum('ki,kj->ij', offsets * weights[:, None], offsets)
        self.cov = (1 - decay - cmu) * self.cov + rank_one * c1 + rank_mu * cmu / (self.sigma * self.sigma)
        damping = 1 + 2 * max(0., np.sqrt((effective - 1) / (d + 1)) - 1) + cs
        self.sigma *= np.exp(min(1., (cs / damping) * (path_length - 1) / 2))

    def converged(self):
        return (self.variances[-1] / self.variances[0] > 1e14
                or self.sigma * np.sqrt(self.variances[-1]) < 1e-11)


class CmaMe(GridSearch):
    """Combine Gaussian mutations with fitness, random-direction and improvement CMA emitters."""

    algorithm = 'cma_me'

    def __init__(self, config: dict):
        super().__init__(config)
        sigma = config['algo'].get('sigma0', 0.15)
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("CMA step size sigma0 must be positive and finite")
        self.center = np.full(self.dim, self.low + 0.5 * (self.high - self.low))
        seed = config['run_params']['seed']
        self.mutation_rng = np.random.default_rng(seed + 1)
        self.strategies = {}
        for offset, name in enumerate(('fitness', 'direction', 'improvement'), start=2):
            rng = np.random.default_rng(seed + offset)
            self.strategies[name] = _CMA(self.center, sigma, int(rng.integers(10_000)))
            if name == 'direction':
                self.direction_rng = rng
        self.direction = self._new_direction()

    def _new_direction(self):
        spans = self.archive.upper_bounds - self.archive.lower_bounds
        return self.direction_rng.standard_normal(len(spans)) * spans

    def _parents(self, n):
        # Mutations and restarts draw from one stream in bin insertion order.
        pool = np.asarray([elite.solution for elite in self.archive.elites.values()])
        return pool[(self.rng.random(n) * len(pool)).astype(int)]

    @staticmethod
    def _blocks(n):
        # Split the total budget evenly, including a final partial generation.
        names = ('gaussian', 'fitness', 'direction', 'improvement')
        size, remainder = divmod(n, len(names))
        start = 0
        for i, name in enumerate(names):
            count = size + int(i < remainder)
            if count:
                yield name, slice(start, start + count)
            start += count

    def _sample(self, n: int) -> np.ndarray:
        batch = np.empty((n, self.dim))
        for name, block in self._blocks(n):
            count = block.stop - block.start
            if name == 'gaussian':
                parents = self._parents(count) if self.archive.elites else self.center
                noise = self.mutation_rng.normal(0, self.sigma, (count, self.dim))
                batch[block] = np.clip(parents + noise, self.low, self.high)
            else:
                batch[block] = self.strategies[name].sample(count, self.low, self.high)
        return batch

    def _update(self, genes: np.ndarray, scores: list[float | None], accepted: list[list[Elite]], feedback: list[Feedback]) -> None:
        """Rank each sampled rule once, even when it fills several bins."""
        for name, block in self._blocks(len(genes)):
            if name == 'gaussian':
                continue

            ranks: dict[int, tuple[float, ...]] = {}
            for i in range(block.start, block.stop):
                score = scores[i]
                if score is None:
                    continue
                if name == 'fitness':
                    # The best viable organism can inform the search even if its
                    # bin already holds a stronger occupant.
                    ranks[i] = (score,)
                elif accepted[i]:
                    if name == 'direction':
                        ranks[i] = (max(float(np.dot(e.features, self.direction)) for e in accepted[i]),)
                    else:
                        result = feedback[i]
                        ranks[i] = (result.new_bins, result.improved_bins, result.gain)

            strategy = self.strategies[name]
            count = block.stop - block.start
            order = sorted(ranks, key=ranks.__getitem__, reverse=True)
            # A single viable rule among many failures provides a useful direction.
            # Restart only on a fully flat block, no eligible parents or convergence.
            flat = count > 1 and len(order) == count and ranks[order[0]] == ranks[order[-1]]
            if order and not flat:
                if name == 'fitness':
                    order = order[:max(1, count // 2)]
                strategy.adapt(genes[order])
                if not strategy.converged():
                    continue
            strategy.reset(self._parents(1)[0] if self.archive.elites else self.center)
            if name == 'direction':
                self.direction = self._new_direction()
