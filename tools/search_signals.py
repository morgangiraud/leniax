"""Run paired behavioral descriptor experiments with the existing Leniax search."""

import argparse
import subprocess
import sys
from pathlib import Path


PAIRS = {
    'E0': ('mass_density', 'mass_speed'),
    'E1': ('mass_density', 'mass_volume'),
    'E2': ('mass_density', 'compactness'),
    'E3': ('mass_volume', 'anisotropy'),
    'E4': ('compactness', 'coherent_speed'),
    'E5': ('coherent_speed', 'deformation'),
    'E6': ('compactness', 'deformation'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('gpu', 'cpu'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--experiments', nargs='+', choices=list(PAIRS), default=list(PAIRS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    parser.add_argument('--budget', type=int, default=16384)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--chunk', type=int, default=64)
    parser.add_argument('--atlas', action='store_true')
    args = parser.parse_args()
    for seed in args.seeds:
        for experiment in args.experiments:
            run = args.output.resolve() / experiment / f'seed-{seed}'
            if run.exists():
                raise FileExistsError(f'Choose a new output directory to preserve {run}')
            x, y = PAIRS[experiment]
            print(f'{experiment}  {x} × {y}  seed {seed}  {run}', flush=True)
            subprocess.run([
                sys.executable, '-m', 'examples.qd_cmame', f'phenotype=[behaviours.{x},behaviours.{y}]',
                'grid.shape=[64,64]', 'grid.signal_bounds=auto',
                f'run_params.seed={seed}', f'algo.budget={args.budget}', f'algo.batch_size={args.batch}',
                f'++algo.chunk_size={args.chunk}', f'++algo.device={args.device}', '++algo.devices=all',
                '++algo.log_freq=8', f'other.atlas={args.atlas}', 'hydra.job.chdir=true', f'hydra.run.dir={run}',
            ], check=True)


if __name__ == '__main__':
    main()
