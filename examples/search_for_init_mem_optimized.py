"""Use the stats-only simulator to select an initial state for one fixed rule."""

import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig

from leniax import helpers, initializations, kernels, loader, runner, statistics, utils
from leniax.lenia import LeniaIndividual

config_path = str(Path(__file__).resolve().parents[1] / 'conf')
config_name = 'config_init_search'


@hydra.main(version_base='1.1', config_path=config_path, config_name=config_name)
def search(cfg: DictConfig) -> None:
    config = utils.get_container(cfg, config_path)
    utils.set_log_level(config)
    world = config['world_params']
    render = config['render_params']
    run = config['run_params']
    key = utils.seed_everything(run['seed'])
    key, inputs = initializations.prepare_batch([LeniaIndividual(config, key)])
    kernel, mapping = kernels.get_kernels_and_mapping(config['kernels_params'], render['world_size'],
                                                       world['nb_channels'], world['R'])
    update = helpers.build_update_fn(kernel.shape, mapping, world.get('get_state_fn_slug', 'v1'), world.get('weighted_average', True))
    compute = statistics.build_compute_stats_fn(world, render)
    stats, _ = runner.run_scan_mem_optimized(key, *inputs, run['max_run_iter'], world['R'], update, compute)
    index = int(stats['N'][0].argmax())
    run['init_cells'] = inputs[0][0, index]
    frames, _, _, stats = helpers.init_and_run(key, config, with_jit=True, stat_trunc=True)
    if not len(frames):
        logging.info('No valid frames for this initial state.')
        return
    cells = frames[:, 0]
    run['init_cells'] = loader.compress_array(cells[0])
    run['cells'] = loader.compress_array(utils.center_and_crop(cells[-1]))
    utils.save_config('0000', config)
    helpers.dump_assets('0000', config, cells, stats)


if __name__ == '__main__':
    search()
