"""Replay one zero-shift discovery per rule and diagnose the old stopping heuristics."""

import argparse
from collections import defaultdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from leniax import discovery, statistics
from tools.search_organisms import PANEL, read, write


def sample(root):
    """Sample one 128² crop uniformly per eligible rule across the fixed panel."""
    pool = defaultdict(list)
    for arm in read(PANEL / 'screen.csv'):
        for row in read(root / arm['id'] / 'candidates.csv'):
            if row['individual'] == 'True' and row['side'] == '128' and row['coherent_speed'] and float(row['coherent_speed']) == 0:
                pool[int(row['rule'])].append((arm['id'], row['id']))
    rng = np.random.default_rng(2304)
    for rule, choices in sorted(pool.items()):
        trial, candidate = choices[rng.integers(len(choices))]
        with np.load(root / trial / 'states.npz') as saved:
            yield dict(rule=rule, trial=trial, candidate=candidate), saved[candidate]


def build_audit(step):
    """Measure change in the final 128 steps. Report where the prior heuristic would have stopped."""
    compute = statistics.build_compute_stats_fn(dict(T=10, R=13), dict(world_size=[128, 128]), descriptors=())

    @jax.jit
    def audit(x, params):
        def advance(carry, _):
            state, shift, center, angle = carry
            following, field = step(state[:, None], params)
            following = following[:, 0]
            stats, shift, center, angle = compute(state, field[:, 0], None, shift, center, angle)
            delta = jnp.abs(state - following).max(axis=(1, 2, 3))
            return (following, shift, center, angle), (stats, delta)

        initial = x, jnp.zeros((len(x), 2), jnp.int32), jnp.zeros((2, len(x))), jnp.zeros(len(x))
        middle, (history, _) = jax.lax.scan(advance, initial, None, length=1024)
        final, (_, changes) = jax.lax.scan(advance, middle, None, length=3072)
        valid = statistics.check_heuristics(history).sum(axis=0)
        mass = history['mass']
        signs = jnp.sign(jnp.diff(mass, axis=0, prepend=mass[:1]))
        previous = jnp.concatenate([jnp.zeros_like(signs[:1]), signs[:-1]])

        def check(count, pair):
            ok, count = statistics.monotonic_heuristic(*pair, count)
            return count, ok

        _, ok = jax.lax.scan(check, jnp.zeros_like(valid), (signs, previous))
        monotone = jnp.where(ok.all(axis=0), 1024, ok.argmin(axis=0))
        return middle[0], final[0], valid, monotone, changes[-128:].max(axis=0)

    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    params = np.array([[r['m'], r['s']] for r in read(PANEL / 'rules.csv')], np.float32)
    audit = build_audit(discovery.simulator((128, 128)))
    records = list(sample(args.root))
    results = []
    for start in range(0, len(records), 64):
        rows, states = zip(*records[start:start + 64])
        inputs = params[[r['rule'] for r in rows]]
        first, last, kept, monotone, delta = jax.device_get(audit(np.stack(states), inputs))
        for i, row in enumerate(rows):
            results.append(dict(**row, localized_1024=discovery.localized(first[i]), localized_4096=discovery.localized(last[i]),
                                valid_steps=int(kept[i]), monotone_steps=int(monotone[i]), max_step_change=float(delta[i])))
    if not results:
        parser.error('No qualifying zero-shift survivors')
    write(args.out, results, list(results[0]))


if __name__ == '__main__':
    main()
