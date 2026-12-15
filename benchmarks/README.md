# Leniax benchmarks

Run from the repository root after `uv sync --locked`. All timings wait for JAX
to finish. Reports separate the first call (which can include compilation) from
the median and raw samples of subsequent warm calls. Start a fresh process for
each comparison. Keep hardware, CPU affinity, versions, seed and workload fixed.

## Quality-diversity search

Time a complete search through the same organism evaluator used by
[MAP-Elites](../examples/qd_map_elites.py) and [CMA-ME](../examples/qd_cmame.py).
The default command measures both algorithms with a separate 16-rule budget
each, split into two generations. For a short CPU check, run

```sh
uv run python -m benchmarks.search --budget 2 --batch-size 1 --output baseline.json
uv run python -m benchmarks.search --budget 2 --batch-size 1 --workers 2 --compare baseline.json
```

Use `--algorithm map_elites` or `--algorithm cma_me` to run one algorithm in
a fresh process. The first call of the second algorithm may reuse JAX
compilations when running both. Each repetition starts from the same seed
with an empty archive and a fresh optimizer. The timer includes rule sampling,
simulation, extraction, isolated validation, optimizer feedback and writing
the output files. The temporary runs are removed after verifying the results.
Use the [search launcher](../README.md) to keep organisms and explore them.

- `--budget` sets the number of proposed rules per search. `--batch-size`
  determines how many rules the optimizer proposes between updates. A final
  partial generation spends the exact remaining budget. Use at least four
  proposals per generation to exercise all four CMA-ME emitters.
- Each proposal uses the [frozen recipe](../experiments/024_discovery_selection/README.md)
  with 32 starts in 128² worlds, tracking through step 256 and independent
  replay to step 4,096. One rule can yield several individuals in multiple bins.
  Cumulative generation metrics show successful rules, individuals, archive
  occupancy and the sum of elite fitness values. Fitness is the fraction of
  starts for the rule that recovered the behavior bin.
- `--workers` sets the CPU extraction pool size. The default of zero runs
  extraction inline. Use `--scratch` for temporary frame storage and
  `--chunk-size` to limit the number of rules evaluated together on each
  device. `--devices all` uses the visible devices on the selected backend.
- `--repetitions` counts timed searches after the first call. `--profile-dir`
  captures one extra untimed JAX trace per algorithm in its own subdirectory.
- `--compare` verifies matching workloads, backend, device kind and CPU
  affinity count. Each speedup compares warm medians for the same algorithm.
  Verification checks a digest of the full sequence of decoded rules, the
  final archive winners and the generation metrics. Floating-point differences
  can alter the search trajectory, especially across devices. Compare speed
  only when these checks pass.

For a paired GPU scaling measurement in a GPU-enabled Python environment,
adapt the visible devices and scratch location to the machine.

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6,7
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m benchmarks.search --device gpu --devices 1 --workers 8 --scratch /dev/shm \
  --budget 128 --batch-size 16 --repetitions 3 --output single.json
python -m benchmarks.search --device gpu --devices all --workers 8 --scratch /dev/shm \
  --budget 128 --batch-size 16 --repetitions 3 --compare single.json --output paired.json
```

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
