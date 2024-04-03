import os
from absl import logging
from omegaconf import DictConfig
import hydra
import functools
import jax.numpy as jnp
import pickle
import math

from ribs.archives import CVTArchive
from ribs.emitters import GaussianEmitter, EvolutionStrategyEmitter
from ribs.schedulers import Scheduler

from leniax.utils import get_container
from leniax import qd as leniax_qd
from leniax import utils as leniax_utils
from leniax import video as leniax_video

# Disable JAX logging https://abseil.io/docs/python/guides/logging
logging.set_verbosity(logging.ERROR)

# # We are not using matmul on huge matrix, so we can avoid parallelising every operation
# # This allow us to increase the numbre of parallel process
# # https://github.com/google/jax/issues/743
# os.environ["XLA_FLAGS"] = ("--xla_cpu_multi_thread_eigen=false " "intra_op_parallelism_threads=1")

cdir = os.path.dirname(os.path.realpath(__file__))
config_path = os.path.join(cdir, "..", "conf")
config_name = "config_qd_cmame"


@hydra.main(version_base="1.1", config_path=config_path, config_name=config_name)
def run(omegaConf: DictConfig) -> None:
    config = get_container(omegaConf, config_path)
    print(config)

    # Seed
    seed = config["run_params"]["seed"]
    rng_key = leniax_utils.seed_everything(seed)

    fitness_domain = (-65, 0)  # negative rastrigin domain in(to maximise)
    features_domain = [[-4, 4], [-4, 4]]
    grid_shape = config["grid"]["shape"]
    assert len(grid_shape) == len(features_domain)

    bins = math.prod(grid_shape)
    archive = CVTArchive(
        bins,
        features_domain,
        seed=seed,
        use_kd_tree=True,
        extra_fields={
            "metadata": ((), object),
        },
    )
    archive.qd_config = config

    # Emitters
    genotype_dims = len(config["genotype"])
    sampling_domain = config["algo"]["sampling_domain"]
    sampling_bounds = [sampling_domain for _ in range(genotype_dims)]
    initial_model = jnp.array(
        [bounds[0] + 0.5 * (bounds[1] - bounds[0]) for bounds in sampling_bounds]
    )  # start the CMA-ES algorithm

    batch_size = config["algo"]["batch_size"]
    mut_sigma0 = config["algo"]["mut_sigma0"]
    sigma0 = config["algo"]["sigma0"]
    emitters = [
        GaussianEmitter(
            archive,
            sigma=mut_sigma0,
            x0=initial_model.flatten(),
            bounds=sampling_bounds,
            batch_size=batch_size,
            seed=seed + 1,
        ),
        EvolutionStrategyEmitter(
            archive,
            x0=initial_model.flatten(),
            sigma0=sigma0,
            ranker="obj",
            bounds=sampling_bounds,
            batch_size=batch_size,
            seed=seed + 2,
        ),
        EvolutionStrategyEmitter(
            archive,
            x0=initial_model.flatten(),
            sigma0=sigma0,
            ranker="rd",
            bounds=sampling_bounds,
            batch_size=batch_size,
            seed=seed + 3,
        ),
        EvolutionStrategyEmitter(
            archive,
            x0=initial_model.flatten(),
            sigma0=sigma0,
            ranker="imp",
            bounds=sampling_bounds,
            batch_size=batch_size,
            seed=seed + 4,
        ),
    ]
    scheduler = Scheduler(archive, emitters)
    eval_fn = functools.partial(leniax_qd.eval_debug, fitness_coef=-1.0)

    # QD search
    metrics = leniax_qd.run_qd_search(rng_key, config, scheduler, fitness_domain, eval_fn, log_freq=1, n_workers=0)

    # Save results
    save_dir = os.getcwd()
    with open(f"{save_dir}/final.p", "wb") as handle:
        pickle.dump(archive, handle, protocol=pickle.HIGHEST_PROTOCOL)
    leniax_utils.save_config(save_dir, archive.qd_config)

    leniax_qd.save_ccdf(scheduler.archive, f"{save_dir}/archive_ccdf.png")
    leniax_qd.save_metrics(metrics, save_dir)
    leniax_qd.save_heatmap(scheduler.archive, fitness_domain, f"{save_dir}/archive_heatmap.png")
    leniax_qd.save_parallel_axes_plot(scheduler.archive, fitness_domain, f"{save_dir}/archive_parralel_plot.png")
    leniax_video.render_qd_search(os.path.join(save_dir, "qd_search.mp4"))


if __name__ == "__main__":
    run()
