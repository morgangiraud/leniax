# Leniax benchmarks

Run from the repository root after `uv sync --locked`. All timings wait for JAX
to finish. Reports separate the first call (which can include compilation) from
the median and raw samples of subsequent warm calls. Start a fresh process for
each comparison. Keep hardware, CPU affinity, versions, seed and workload fixed.

## Quality-diversity search

Try a short CPU run and verify another run against its JSON report.

```sh
uv run python -m benchmarks.search --batch-size 2 --starts 2 --steps 32 --output baseline.json
uv run python -m benchmarks.search --batch-size 2 --starts 2 --steps 32 --compare baseline.json
```

The default workload replays the first population from
[`config_qd_cmame.yaml`](../conf/config_qd_cmame.yaml). Four emitters produce
16 candidates with 32 starts each on 128×128 grids over 1,024 steps. For the
full batch run

```sh
uv run python -m benchmarks.search --seed 1 --generation 1 --repetitions 3 --output full.json
```

- The timed evaluator includes initialization, kernel preparation, simulation
  and scoring. Optimizer setup, archive updates, plotting and rendering are
  outside the timer. Throughput counts candidate parameter sets per second.
- For later populations, `--generation N` first replays N−1 generations through
  the reference evaluator and optimizer. These untimed calls can warm caches.
  Try several generations and seeds before extrapolating to a full search.
- The report includes candidate genes and PRNG keys. `--compare FILE` checks that
  the workloads, backend, device kind and logical CPU counts agree, then verifies
  exact fitness, tied winning indices and archive bin assignments plus matching behavior descriptors
  (`rtol=1e-5`, `atol=1e-6`) before reporting the warm median speedup.
- The report includes coverage after one archive update and the number of new
  bins whose best candidate reaches the step limit. The rate divides that count
  by evaluator time. This is a proxy for discovery throughput. Measuring an entire
  search also requires timing optimizer updates, checkpoints and rendering.
- Use `--device gpu` with an accelerator-enabled JAX installation.
  The memory fields report process peak RSS and, where available, device
  allocation high water marks in bytes. They include setup and earlier calls.

## Simulation, gradients and convolutions

```sh
uv run python -m benchmarks.run 'bench.tasks=[single_run,gradient]' 'bench.multipliers=[1]' bench.fft=true bench.repetitions=3
uv run python -m benchmarks.run -cn potential bench.burnin=2 bench.repetitions=5
uv run --extra optim python -m benchmarks.run -cn pipeline bench.repetitions=3
```

Each task receives its own configuration for each multiplier. The multiplier
scales channels, batch size and simulation steps, while the kernel radius
scales logarithmically. Use `bench.device=gpu` to select a GPU.
The older `python benchmarks/run.py bench.task=single_run` form also works.

- `single_run` times the full simulation with histories and statistics.
  `gradient` computes the terminal mean squared error against the initial state
  and differentiates it with respect to growth parameters. Both support FFT.
- `potential` compares direct convolution variants on the same inputs across
  layouts. `pipeline` compares two ways of splitting PRNG keys in a Flax model.
- After the first call, `bench.burnin` extra calls are untimed. Leaving
  `bench.repetitions=null` adds a calibration call and chooses 3 to 1,000
  warm repetitions. Output checks run outside the timer, across repetitions
  and equivalent implementations. Each Hydra run writes a separate
  `results.json` under its output directory.

The original harness was inspired by [pyhpc-benchmarks](https://github.com/dionhaefner/pyhpc-benchmarks).
