"""Re-evaluate full-length MAP-Elites winners on a density and speed grid."""

from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from leniax import helpers, qd
from leniax.constant import NB_STATS_STEPS
from leniax.map_elites import Elite, GridArchive


def analyze(path: Path, means: dict, deviations: dict) -> None:
    archive = GridArchive.load(path)
    config = deepcopy(archive.qd_config)
    config['grid'] = {'shape': [10, 10], 'features_domain': [[0, 1], [0, 1]]}
    config['phenotype'] = ['behaviours.mass_density', 'behaviours.mass_speed']
    grid = GridArchive(config)
    limit = config['run_params']['max_run_iter']
    for elite in archive.elites.values():
        if elite.fitness < limit or 'best_init_idxs' not in elite.metadata['algo']:
            continue
        candidate = deepcopy(elite.metadata)
        key, starts = qd.replay_initial_states(candidate)
        candidate['run_params']['init_cells'] = starts[candidate['algo']['best_init_idxs'][0]]
        _, _, _, stats = helpers.init_and_run(key, candidate, stat_trunc=True)
        if not stats['N']:
            continue
        for name, values in stats.items():
            if name != 'N':
                window = values[-NB_STATS_STEPS:]
                means.setdefault(name, []).append(float(window.mean()))
                deviations.setdefault(name, []).append(float(window.std()))
        descriptors = [means['mass_density'][-1], means['mass_speed'][-1]]
        grid.add(Elite(elite.solution, float(stats['N']), descriptors, elite.metadata))

    qd.save_heatmap(grid, (0, limit), str(path.with_name('behaviour_archive_heatmap.png')))
    grid.save(path.with_name('behaviour_final.json'))


def run() -> None:
    directory = Path(__file__).resolve().parents[1] / 'experiments'
    means, deviations = {}, {}
    for path in sorted(directory.rglob('final.json')):
        analyze(path, means, deviations)
    if not means:
        return

    for suffix, stats in [('mean', means), ('std', deviations)]:
        fig, axes = plt.subplots(len(stats), figsize=(10, 10), squeeze=False)
        for ax, (name, values) in zip(axes[:, 0], stats.items()):
            ax.set_title(f'{name} {suffix}')
            ax.plot(values, np.zeros_like(values), 'x')
        fig.tight_layout()
        fig.savefig(directory / f'all_{suffix}_stats.png')
        plt.close(fig)


if __name__ == '__main__':
    run()
