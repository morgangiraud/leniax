"""Experiment 025 secondary panel. Stop at a fixed time after the first generation."""

import argparse
import csv
from statistics import mean
from copy import copy
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

SEEDS = (711, 712, 713)
WINDOW = 20.
BATCH = 16


def trial_order():
    for i, seed in enumerate(SEEDS):
        for j, algorithm in enumerate(("map_elites", "cma_me")):
            order = ("before", "after") if (i + j) % 2 == 0 else ("after", "before")
            for version in order:
                yield algorithm, seed, version


def worker(root, algorithm, seed, version):
    """Instrument only this subprocess. Snapshot the last fully timed generation."""
    from leniax.map_elites import GridSearch

    writer = None
    if version == "after":
        from leniax.organism_search import DiscoveryWriter

        original_append = DiscoveryWriter.append

        def append(instance, found):
            nonlocal writer
            writer = instance
            return original_append(instance, found)

        DiscoveryWriter.append = append

    original_tell = GridSearch.tell
    start = snapshot = None
    elapsed = []

    def tell(optimizer, *args):
        nonlocal start, snapshot
        outcome = original_tell(optimizer, *args)
        now = perf_counter()
        if start is None:
            start = now
        if now - start <= WINDOW:
            elapsed.append(now - start)
            snapshot = copy(optimizer.archive)
            snapshot.elites = optimizer.archive.elites.copy()
            return outcome

        if version == "before":
            snapshot.save(root / "final.json")
        else:
            archive = {"-".join(map(str, k)): e.metadata["id"] for k, e in snapshot.elites.items()}
            winners = set(archive.values())
            selected = [row for row in writer.metadata["individuals"] if row["id"] in winners]
            (root / "retained.json").write_text(json.dumps(dict(archive=archive, individuals=selected)))
        timing = dict(algorithm=algorithm, seed=seed, version=version, window=WINDOW, batch_size=BATCH,
                      timed_rules=(len(elapsed) - 1) * BATCH, seconds=elapsed[-1], next_seconds=now - start,
                      checkpoints=elapsed)
        (root / "timing.json").write_text(json.dumps(timing) + "\n")
        raise SystemExit(0)

    GridSearch.tell = tell
    command = "qd_map_elites" if algorithm == "map_elites" else "qd_cmame"
    sys.argv = [command, "algo.budget=16384", f"algo.batch_size={BATCH}", f"run_params.seed={seed}",
                "++algo.device=gpu", "++algo.log_freq=16384", "other.atlas=false",
                "hydra.job.chdir=true", f"hydra.run.dir={root}"]
    if version == "after":
        sys.argv.append(f"++algo.workers={BATCH}")
    import_module("examples." + command).run()
    raise RuntimeError("Safety cap reached before the end of the window")


def run(before, output):
    for algorithm, seed, version in trial_order():
        target = output / version / f"{algorithm}-{seed}"
        source = before if version == "before" else Path.cwd()
        if (target / "timing.json").exists():
            continue
        target.mkdir(parents=True, exist_ok=True)
        with (target / "console.log").open("w") as log:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", algorithm, str(seed), version,
                            "--output", str(target)], cwd=source, env={**os.environ, "PYTHONPATH": str(source)},
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        record = json.loads((target / "timing.json").read_text())
        print(version, target.name, record["timed_rules"], "timed proposals", flush=True)


def validate_cut(row):
    points = json.loads(row["checkpoints"]) if isinstance(row["checkpoints"], str) else row["checkpoints"]
    if (float(row["window"]) != WINDOW or int(row["batch_size"]) != BATCH or not points or points[0] != 0
            or any(a >= b for a, b in zip(points, points[1:])) or int(row["timed_rules"]) != (len(points) - 1) * BATCH
            or not points[-1] == float(row["seconds"]) <= WINDOW < float(row["next_seconds"])):
        raise ValueError("The timing window must count only complete generations")


def report(source, output):
    from tools.benchmark_evolution import METRICS, audit_archive

    if source.is_file():
        with source.open(newline="") as file:
            runs = list(csv.DictReader(file))
    else:
        runs = []
        for algo, seed, version in trial_order():
            root = source / version / f"{algo}-{seed}"
            timing = json.loads((root / "timing.json").read_text())
            row = audit_archive(root, version, timing, manifest="retained.json")
            runs.append(row)
            print(algo, seed, version, row["cells"], "cells", flush=True)

    if [(r["algorithm"], int(r["seed"]), r["version"]) for r in runs] != list(trial_order()):
        raise ValueError("Expected all three paired seeds in trial order")
    for row in runs:
        validate_cut(row)
    summary = []
    for algo in ("map_elites", "cma_me"):
        for version in ("before", "after"):
            group = [r for r in runs if (r["algorithm"], r["version"]) == (algo, version)]
            metrics = {key: round(mean(float(r[key]) for r in group), 4) for key in ("timed_rules", *METRICS)}
            summary.append(dict(algorithm=algo, version=version, **metrics))
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("timed_runs.csv", runs), ("timed_summary.csv", summary)):
        if source.resolve() != (output / name).resolve():
            with (output / name).open("w", newline="") as file:
                writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    action.add_argument("--before", type=Path, help="Run trials against this isolated baseline checkout")
    action.add_argument("--source", type=Path, help="Recompute the report from a timed output directory or timed_runs.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.worker:
        algorithm, seed, version = args.worker
        worker(output, algorithm, int(seed), version)
    elif args.before:
        run(args.before.resolve(), output)
    else:
        report(args.source.resolve(), output)


if __name__ == "__main__":
    main()
