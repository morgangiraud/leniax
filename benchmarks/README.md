# Leniax benchmarks

Run from the repository root after `uv sync --locked`. All timings wait for JAX
to finish. Reports separate the first call (which can include compilation) from
the median and raw samples of subsequent warm calls. Start a fresh process for
each comparison. Keep hardware, CPU affinity, versions, seed and workload fixed.

## Quality-diversity search

Try a short CPU run and verify another run against its JSON report.

```sh
uv run python -m benchmarks.search --batch-size 8 --starts 2 --steps 32 --output baseline.json
uv run python -m benchmarks.search --batch-size 8 --starts 2 --steps 32 --staged --screening-steps 16 --compare baseline.json
```

The default workload replays the first population from
[`config_qd_cmame.yaml`](../conf/config_qd_cmame.yaml). CMA-ME samples
16 candidates with 32 starts each on 128×128 grids over 1,024 steps. For the
full batch run

```sh
uv run python -m benchmarks.search --seed 1 --generation 1 --repetitions 3 --output full.json
uv run python -m benchmarks.search --seed 1 --generation 1 --repetitions 3 --staged --compare full.json --output staged.json
```

- Select `--algorithm cma_me` (default) or `--algorithm map_elites`. Generate
  a baseline for each. Reports from the original four-emitter benchmark without
  an algorithm field are interpreted as CMA-ME.
- `--batch-size` counts the total candidates per generation. To repeat a
  historical CMA-ME workload, multiply its per-emitter size by four. Use
  `--batch-size 16` to reproduce the original default.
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

### Reproducing CMA-ME searches

The optimizer uses the seeded Gaussian, fitness, random-direction and improvement
groups in that order. It preserves the original covariance update and the
`1e-6` adjustment near grid boundaries. If a sampled row is still out of bounds
after 256 attempts, the search clips that row to the sampling domain.
Exact candidate sequences can vary with the numerical libraries and hardware,
especially for higher-dimensional covariance matrices.

### How screening works

The default benchmark and library evaluator run all starts to the step limit.
The [CMA-ME](../examples/qd_cmame.py) and [MAP-Elites](../examples/qd_map_elites.py)
examples enable staged evaluation by default. Pass `++algo.staged=false` to disable it or
`++algo.screening_steps=144` to change the first pass. The matching library
options are `staged=True` and `screening_steps=144`.

The first pass keeps the three statistics required by the stopping rules plus
the behavior descriptors requested by the configuration. A failed start can
never recover under these rules. Only starts that reach the cutoff can need a
longer history. They replay from their original initial states so the full
history of motion and survival is preserved. Replay batches round up to a power
of two and ignore padded entries when scoring. For dense survivor sets the
second pass uses the complete original batch. Custom update rules always run
the reference path. Short runs at or below the cutoff use a single pass.

The extra pass can slow down populations with high survival rates. Compare
paired runs with the same seed and generation, including late generations in
your target workload. Use a shorter cutoff only after measuring the tradeoff
between replay cost and the number of survivors.

## Simulation, gradients and convolutions

```sh
uv run python -m benchmarks.run 'bench.tasks=[single_run,gradient]' 'bench.multipliers=[1]' bench.fft=true bench.repetitions=3
uv run python -m benchmarks.run -cn potential bench.burnin=2 bench.repetitions=5
uv run python -m benchmarks.run -cn pipeline bench.repetitions=3
```

Each task receives its own configuration for each multiplier. The multiplier
scales channels, batch size and simulation steps, while the kernel radius
scales logarithmically. Use `bench.device=gpu` to select a GPU.
The older `python benchmarks/run.py bench.task=single_run` form also works.

- `single_run` times the full simulation with histories and statistics.
  `gradient` computes the terminal mean squared error against the initial state
  and differentiates it with respect to growth parameters. Both support FFT.
- `potential` compares direct convolution variants on the same inputs across
  layouts. `pipeline` compares two ways of splitting PRNG keys in the shared JAX neural model.
- After the first call, `bench.burnin` extra calls are untimed. Leaving
  `bench.repetitions=null` adds a calibration call and chooses 3 to 1,000
  warm repetitions. Output checks run outside the timer, across repetitions
  and equivalent implementations. Each Hydra run writes a separate
  `results.json` under its output directory.

The original harness was inspired by [pyhpc-benchmarks](https://github.com/dionhaefner/pyhpc-benchmarks).
