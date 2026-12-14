"""Run the Hydra microbenchmarks. See benchmarks/README.md for examples."""

import copy
import json
import logging
from pathlib import Path

import hydra
import jax
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from leniax import utils

if __package__:
    from . import utilities
    from .tasks import potential, single_run
else:  # Support python benchmarks/run.py as well as python -m benchmarks.run.
    import utilities
    from tasks import potential, single_run


def make_run_fn(task, key, config, multiplier):
    if task in potential.TASKS:
        return potential.make_run_fn(key, config, multiplier, task)
    if task in {"single_run", "gradient"}:
        return single_run.make_run_fn(key, config, multiplier, gradient=task == "gradient")
    if task in {"pipeline", "pipeline_with_rng"}:
        if __package__:
            from .tasks import pipeline
        else:
            from tasks import pipeline

        return pipeline.make_run_fn(key, config, multiplier, jit_rng=task == "pipeline_with_rng")
    raise ValueError(f"Unknown benchmark task {task!r}")


def run_cases(config):
    options = config["bench"]
    tasks = options.get("task") or options["tasks"]
    if isinstance(tasks, str):
        tasks = [tasks]
    seed = utils.seed_everything(config["run_params"]["seed"])
    records = []
    for multiplier in options["multipliers"]:
        if multiplier <= 0:
            raise ValueError("Multipliers must be positive")
        # Equivalent implementations share inputs regardless of task order.
        key = jax.random.fold_in(seed, multiplier)
        references = {}
        for task in tasks:
            run = make_run_fn(task, key, copy.deepcopy(config), multiplier)
            times, result = utilities.measure(run, options["repetitions"], options["burnin"])
            if task in potential.TASKS:
                if task.startswith("potential_clast"):
                    result = np.moveaxis(result, -1, 1)
                group = "potential"
            elif task in {"pipeline", "pipeline_with_rng"}:
                group = "pipeline"
            else:
                group = task
            if group in references:
                utilities.assert_consistent(references[group], result)
            else:
                references[group] = result
            logging.info("%s ×%d first %.6fs, warm median %.6fs", task, multiplier,
                         times["first_seconds"], times["median_seconds"])
            records.append({"task": task, "multiplier": multiplier, **times})
    if not records:
        raise ValueError("Specify at least one task and multiplier")
    return records


@hydra.main(version_base="1.3", config_path=".", config_name="base")
def bench(cfg: DictConfig):
    device = jax.devices(cfg.bench.device)[0]
    with jax.default_device(device):
        config = utils.get_container(cfg, str(Path(__file__).parent))
        records = run_cases(config)
    report = {"environment": utilities.environment(device), "config": config, "results": records}
    output = Path(HydraConfig.get().runtime.output_dir) / "results.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    logging.info("Wrote %s", output)


if __name__ == "__main__":
    bench()
