"""Time full evolutionary searches with the frozen organism discovery pipeline."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import jax

from leniax import qd, utils
from leniax.organism_search import DISCOVERY

if __package__:
    from . import utilities
else:
    import utilities


ALGORITHMS = ('map_elites', 'cma_me')
COUNTERS = ('evaluations', 'archive_bins', 'successful_rules', 'individuals', 'qd_score')


def benchmark(config, repetitions, *, devices, workers=0, chunk_size=None, scratch=None, profile_dir=None):
    """Repeat the same seeded search in fresh directories, including archive export."""
    algo = config['algo']
    workload = {
        'algorithm': algo['algorithm'],
        'budget': algo['budget'],
        'batch_size': algo['batch_size'],
        'seed': config['run_params']['seed'],
        'recipe': {**asdict(DISCOVERY), 'shape': list(DISCOVERY.shape)},
        'isolation_steps': config['run_params']['max_run_iter'],
        'world_params': config['world_params'],
        'kernels_params': config['kernels_params'],
        'genotype': config['genotype'],
        'grid': config['grid'],
        'phenotype': config['phenotype'],
        'sampling_domain': algo['sampling_domain'],
        'mut_sigma0': algo['mut_sigma0'],
        'sigma0': algo['sigma0'],
    }
    paths = []

    def run():
        path = Path(directory) / str(len(paths))
        paths.append(path)
        result = qd.run_qd_search(config, path, devices=devices, workers=workers, chunk_size=chunk_size, scratch=scratch)
        history = [{name: row[name] for name in COUNTERS} for row in result['generations']]
        if history[-1]['evaluations'] != algo['budget']:
            raise AssertionError('Incomplete search budget')
        return history

    with TemporaryDirectory() as directory:
        times, history = utilities.measure(run, repetitions)
        environment = utilities.environment(*devices)
        if profile_dir is not None:
            with jax.profiler.trace(str(profile_dir)):
                traced = jax.block_until_ready(run())
            utilities.assert_consistent(history, jax.device_get(traced))

        # Verify the sampled rules and identities of all winners outside the timer.
        result = _outcome(paths[0])
        for path in paths[1:]:
            if _outcome(path) != result:
                raise AssertionError('Sampled rules or archive winners changed between repetitions')

    final = history[-1]
    seconds = times['median_seconds']
    return {
        'workload': workload,
        'environment': environment,
        'workers': workers,
        'chunk_size': chunk_size,
        'profile_dir': str(profile_dir) if profile_dir is not None else None,
        'timing': times,
        'candidates_per_second': final['evaluations'] / seconds,
        'starts_per_second': final['evaluations'] * DISCOVERY.starts / seconds,
        'individuals_per_second': final['individuals'] / seconds,
        'archive_bins_per_second': final['archive_bins'] / seconds,
        'generations': history,
        'outcome': result,
    }


def _outcome(path):
    data = json.loads((path / 'discovery.json').read_text(encoding='utf-8'))
    records = {r['id']: r for r in data['individuals']}
    winners = {cell: [records[key][field] for field in ('id', 'rule', 'start', 'step', 'cell')]
               for cell, key in data['archive'].items()}
    return {'rules_sha256': hashlib.sha256(json.dumps(data['rules']).encode()).hexdigest(), 'winners': winners}


def compare(baseline, current):
    """Report speedup only for identical workloads, outcomes and hardware kinds."""
    if baseline['workload'] != current['workload']:
        raise ValueError('Cannot compare different search settings')
    for key in ('backend', 'device', 'logical_cpus'):
        if baseline['environment'][key] != current['environment'][key]:
            raise ValueError(f'Cannot compare runs with different {key}')
    for report in (baseline, current):
        env = report['environment']
        if any(d['kind'] != env['device'] for d in env['devices']):
            raise ValueError('Cannot compare runs with mixed device kinds')
    if baseline['outcome'] != current['outcome']:
        raise AssertionError('Sampled rules or archive winners changed')
    utilities.assert_consistent(baseline['generations'], current['generations'])
    return baseline['timing']['median_seconds'] / current['timing']['median_seconds']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm', choices=(*ALGORITHMS, 'both'), default='both')
    parser.add_argument('--device', choices=('cpu', 'gpu', 'tpu'), default='cpu')
    parser.add_argument('--devices', default='1', help="Number of local devices to use, or 'all'")
    parser.add_argument('--workers', type=int, default=0, help='Parallel extraction workers, zero for serial')
    parser.add_argument('--scratch', type=Path, help='Directory for transient observation frames')
    parser.add_argument('--chunk-size', type=int, help='Maximum rules prepared per device at a time')
    parser.add_argument('--profile-dir', type=Path, help='Trace one extra warm search per algorithm')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--budget', type=int, default=16, help='Total proposals per algorithm')
    parser.add_argument('--batch-size', type=int, default=8, help='Proposals per generation')
    parser.add_argument('--repetitions', type=int, default=1, help='Timed searches after the first call')
    parser.add_argument('--output', type=Path, help='Save the JSON report to this file')
    parser.add_argument('--compare', type=Path, help='Verify parity and compare with a prior report')
    args = parser.parse_args()
    if min(args.budget, args.batch_size, args.repetitions) < 1:
        parser.error('Budget, batch size and repetitions must be positive')
    if args.workers < 0 or (args.chunk_size is not None and args.chunk_size < 1):
        parser.error('Use a nonnegative worker count and a positive chunk size')
    if args.compare and args.output and args.compare.resolve() == args.output.resolve():
        parser.error('Choose an output file different from the baseline')
    try:
        devices = qd.search_devices(args.device, args.devices)
    except ValueError as error:
        parser.error(str(error))

    directory = str(Path(__file__).resolve().parents[1] / 'conf')
    with hydra.initialize_config_dir(config_dir=directory, version_base='1.3'):
        cfg = hydra.compose(config_name='config_qd_cmame')
    cfg.run_params.seed = args.seed
    cfg.algo.batch_size = args.batch_size
    cfg.algo.budget = args.budget
    reports = {}
    baseline = json.loads(args.compare.read_text(encoding='utf-8')) if args.compare else None
    for name in ALGORITHMS if args.algorithm == 'both' else (args.algorithm,):
        if baseline is not None and name not in baseline:
            parser.error(f'Baseline is missing {name}')
        cfg.algo.algorithm = name
        config = utils.get_container(cfg, directory)
        with jax.default_device(devices[0]):
            report = benchmark(config, args.repetitions, devices=devices, workers=args.workers, scratch=args.scratch,
                               chunk_size=args.chunk_size, profile_dir=args.profile_dir / name if args.profile_dir else None)
        if baseline is not None:
            report['speedup'] = compare(baseline[name], report)
        reports[name] = report
    output = json.dumps(reports, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(output + '\n', encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
