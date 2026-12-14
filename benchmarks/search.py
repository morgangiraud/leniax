"""Time evaluation of a seeded search population, including initialization and scoring."""

import argparse
import json
from pathlib import Path

import hydra
import jax
import numpy as np

from leniax import qd, utils
from leniax.lenia import LeniaIndividual

if __package__:
    from . import utilities
else:
    import utilities


def population(config, generation):
    """Replay earlier generations outside the timer using the reference evaluator."""
    if generation < 1:
        raise ValueError("Generation numbers start at one")
    key = utils.seed_everything(config["run_params"]["seed"])
    optimizer = qd.build_optimizer(config)
    if generation > 1:
        advance = qd.build_eval_lenia_config_mem_optimized_fn(config)
    for i in range(1, generation + 1):
        genes = optimizer.ask()
        key, *subkeys = jax.random.split(key, 1 + len(genes))
        batch = [LeniaIndividual(config, k, g) for k, g in zip(subkeys, genes)]
        if i == generation:
            return optimizer, batch
        scored = advance(batch)
        optimizer.tell([ind.fitness for ind in scored], [ind.features for ind in scored], [ind.get_config() for ind in scored])


def benchmark(config, generation, repetitions, *, staged=False, screening_steps=144):
    optimizer, batch = population(config, generation)
    evaluate = qd.build_eval_lenia_config_mem_optimized_fn(config, staged=staged, screening_steps=screening_steps)

    def run():
        scored = evaluate(batch)
        return {
            "fitness": [ind.fitness for ind in scored],
            "features": [ind.features for ind in scored],
            "winners": [ind.qd_config["algo"]["best_init_idxs"] for ind in scored],
        }

    workload = {
        "algorithm": optimizer.algorithm,
        "generation": generation,
        "seed": config["run_params"]["seed"],
        "steps": config["run_params"]["max_run_iter"],
        "starts": config["run_params"]["nb_init_search"],
        "world_size": config["render_params"]["world_size"],
        "world_params": config["world_params"],
        "kernels_params": config["kernels_params"],
        "genotype": config["genotype"],
        "grid": config["grid"],
        "phenotype": config["phenotype"],
        "initialization": config["algo"]["init_slug"],
        "candidates": len(batch),
        "genes": [np.asarray(ind.params).tolist() for ind in batch],
        "keys": [ind.rng_key.tolist() for ind in batch],
    }
    times, result = utilities.measure(run, repetitions)
    archive = optimizer.archive

    def full_length_bins():
        return sum(int(elite.fitness >= workload["steps"]) for elite in archive.elites.values())

    # Apply exactly one generation outside the timer, even after repeated evaluations.
    before = full_length_bins()
    optimizer.tell(result["fitness"], result["features"], [ind.get_config() for ind in batch])
    new_bins = full_length_bins() - before
    return {
        "bins": [list(map(int, archive.get_index(np.asarray(features)))) for features in result["features"]],
        "occupied_bins": len(archive.elites),
        "coverage_percent": archive.coverage * 100,
        "new_full_length_bins": new_bins,
        "new_full_length_bins_per_second": new_bins / times["median_seconds"],
        "workload": workload,
        "evaluator": {"staged": staged, "screening_steps": screening_steps if staged else None},
        "timing": times,
        "candidates_per_second": len(batch) / times["median_seconds"],
        "fitness": np.asarray(result["fitness"]).tolist(),
        "features": np.asarray(result["features"]).tolist(),
        "winners": result["winners"],
    }


def compare(baseline, current):
    # Original reports predate the selector and always used the four CMA-ME emitters.
    if {"algorithm": "cma_me", **baseline["workload"]} != {"algorithm": "cma_me", **current["workload"]}:
        raise ValueError("Cannot compare different search populations or simulation settings")
    for key in ("backend", "device", "logical_cpus"):
        if baseline["environment"][key] != current["environment"][key]:
            raise ValueError(f"Cannot compare runs with different {key}")
    if baseline["fitness"] != current["fitness"] or baseline["winners"] != current["winners"]:
        raise AssertionError("Search fitness or winning starts changed")
    utilities.assert_consistent(baseline["features"], current["features"])
    for name in ("bins", "occupied_bins", "new_full_length_bins"):
        if baseline[name] != current[name]:
            raise AssertionError(f"Archive metric {name} changed")
    return baseline["timing"]["median_seconds"] / current["timing"]["median_seconds"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["cma_me", "map_elites"], default="cma_me")
    parser.add_argument("--device", choices=["cpu", "gpu", "tpu"], default="cpu")
    parser.add_argument("--staged", action="store_true", help="Screen starts before replaying survivors")
    parser.add_argument("--screening-steps", type=int, default=144)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--generation", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--starts", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16, help="Candidates per generation")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path, help="Save the JSON report to this file")
    parser.add_argument("--compare", type=Path, help="Verify parity and compare with a prior report")
    args = parser.parse_args()
    if min(args.screening_steps, args.generation, args.steps, args.starts, args.batch_size, args.repetitions) < 1:
        parser.error("Workload sizes, generation and repetitions must be positive")
    if args.compare and args.output and args.compare.resolve() == args.output.resolve():
        parser.error("Choose an output file different from the baseline")

    directory = str(Path(__file__).resolve().parents[1] / "conf")
    with hydra.initialize_config_dir(config_dir=directory, version_base="1.3"):
        cfg = hydra.compose(config_name="config_qd_cmame")
    cfg.run_params.seed = args.seed
    cfg.run_params.max_run_iter = args.steps
    cfg.run_params.nb_init_search = args.starts
    cfg.algo.batch_size = args.batch_size
    cfg.algo.algorithm = args.algorithm
    config = utils.get_container(cfg, directory)
    device = jax.devices(args.device)[0]
    with jax.default_device(device):
        report = benchmark(config, args.generation, args.repetitions, staged=args.staged, screening_steps=args.screening_steps)
    report["environment"] = utilities.environment(device)
    if args.compare:
        report["speedup"] = compare(json.loads(args.compare.read_text(encoding="utf-8")), report)
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
