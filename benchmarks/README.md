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
uv run python -m benchmarks.search --workers 16 --repetitions 5 --compare staged.json --output parallel.json
```

- Select `--algorithm cma_me` (default) or `--algorithm map_elites`. Generate
  a baseline for each. Reports from the original four-emitter benchmark without
  an algorithm field are interpreted as CMA-ME.
- The default `--archive discovery` includes the extra replay for deformation.
  Use `--archive legacy` when comparing against earlier density × speed reports.
  The other options are `coverage` and `locomotion`.
- `--batch-size` counts the total candidates per generation. To repeat a
  historical CMA-ME workload, multiply its per-emitter size by four. Use
  `--batch-size 16` to reproduce the original default.
- The timed evaluator includes initialization, kernel preparation, simulation
  and scoring. Optimizer setup, archive updates, plotting and rendering are
  outside the timer. Throughput counts candidate parameter sets per second.
- For later populations, `--generation N` first replays N−1 generations through
  the full evaluator and optimizer with the selected devices, chunk size and
  FFT mode. These untimed calls can warm caches.
  Try several generations and seeds before extrapolating to a full search.
- The report includes candidate genes and PRNG keys. `--compare FILE` checks that
  the workloads, backend, device kind and logical CPU counts agree, then verifies
  exact fitness, tied winning indices and archive bin assignments plus matching behavior descriptors
  (`rtol=1e-5`, `atol=1e-6`) before reporting the warm median speedup.
- The report includes coverage after one archive update and the number of new
  bins whose best candidate reaches the step limit. The rate divides that count
  by evaluator time. This is a proxy for discovery throughput. Measuring an entire
  search also requires timing optimizer updates, checkpoints and rendering.
- The memory fields report process peak RSS and, where available, each device's
  allocation high water mark in bytes. They include setup and earlier calls.

### CPU workers and memory

`--workers 16` runs up to 16 independent starts on one CPU device. Each worker
uses a compiled loop that exits at the first failed frame, even while other
starts continue. It retains at most 128 samples per requested descriptor.
The worker path bypasses screening and replay. With one worker the benchmark
uses the full reference or, with `--staged`, the batched screening path.

`--chunk-size N` caps the candidates prepared simultaneously on each device.
For example, `--chunk-size 4 --starts 32` initializes at most 128 worlds
per device at once. Lower the cap to reduce peak memory. A small cap can
leave workers idle while the last surviving start finishes. Each candidate
keeps the original random key and start count. The optimizer sees exactly
one ordered population per generation, including a partial final batch.

### Local GPUs and profiling

Use a [GPU-enabled environment](../docs/installation.md). For scaling tests,
hold the population constant and choose enough candidates to occupy every GPU.

```sh
python -m benchmarks.search --device gpu --batch-size 256 --chunk-size 64 --output reference.json
python -m benchmarks.search --device gpu --staged --batch-size 256 --chunk-size 64 --repetitions 5 --compare reference.json --output gpu1.json
python -m benchmarks.search --device gpu --devices 4 --staged --batch-size 256 --chunk-size 64 --repetitions 5 --compare gpu1.json --output gpu4.json
python -m benchmarks.search --device gpu --staged --profile-dir traces
```

The scheduler divides a generation into contiguous chunks and distributes
whole chunks round-robin. If there are too few full chunks, it balances
candidates across devices. A host thread per device initializes, simulates
and scores its chunks locally. The host combines the compact
results in input order. There is no cross-device synchronization per frame.
Select a count with `--devices 2` or all visible devices with `--devices all`.
Use one worker per device for this path. The comparator allows different device
counts while requiring a common device kind and matching results.

`--profile-dir` traces one extra warm evaluation after measurements. Inspect
the compressed trace under `traces/plugins/profile/` in a trace viewer.
On CPU-only hosts a useful dispatch check is
`XLA_FLAGS=--xla_force_host_platform_device_count=4 python -m benchmarks.search --devices all --staged`.
This emulates four CPU devices. GPU throughput and memory require a GPU run.

`--real-fft` stores only the nonnegative frequencies along the final axis.
Small rounding differences can change survival, tied winners or bins. Use the
same FFT mode for both sides of a scaling test. Full complex FFT is the default.

### Measured B200 results

The commands above use seed 1 and the first CMA-ME generation, with **256
candidates × 32 starts** on 128×128 worlds for up to 1,024 steps. On one
machine with JAX 0.6.2 and the CUDA 12 plugin, the warm median of five
staged evaluations was 1.322 s on one B200 and 0.421 s on four B200s.
That is **3.14×** the throughput, from 194 to 607 candidates per second.
Both matched the full single-GPU reference on fitness, all tied winning
starts, descriptors and archive bins. Each GPU prepared at most 64 candidates.

To include JAX startup, compilation, optimizer updates and archive writes,
run a fresh process for each device count. These searches keep the same
population size, full complex FFT and 4,096-candidate budget.

```sh
for count in 1 4; do
    python examples/qd_cmame.py ++algo.device=gpu ++algo.devices=$count \
        algo.batch_size=256 ++algo.chunk_size=64 ++algo.log_freq=4 \
        other.atlas=false
done
```

The complete runs took 33.25 s on one B200 and 24.34 s on four, a 1.37×
speedup in a single paired trial. Metrics and all 124 elites matched,
including the 17 bins that reached the full step limit. The CPU search below
uses 16 candidates per generation, so its optimizer follows a different path.

The default 16-candidate workload is much smaller. On a single B200 the
full evaluator took 0.542 s and the staged evaluator took 0.158 s. One
candidate lasted 843 frames on GPU and 840 on CPU. Small numerical differences
can grow over time, so keep the backend fixed when validating a speedup.

### Measured CPU results

For seed 1, generation 1 of the default CMA-ME workload, the following
measurements used the same 16 logical CPUs on a Xeon Platinum 8570, Python
3.12.3 and JAX 0.6.2. The baseline was commit `f0195c5`. Times include
preparation, simulation and scoring. Medians use three warm baseline calls
and five warm worker calls, with a fresh process for each row.

| Evaluator | Median seconds | Candidates/s | Peak RSS |
|---|---:|---:|---:|
| Full reference | 92.051 | 0.17 | 887 MiB |
| Previous staged search | 14.996 | 1.07 | 859 MiB |
| 16 CPU workers | 0.722 | 22.16 | 553 MiB |
| 16 CPU workers, four candidates per chunk | 0.878 | 18.22 | 490 MiB |

The 16-worker run was 20.8× faster than the previous staged search and
127.5× faster than the full reference. All four runs agreed on fitness,
tied starts and archive bins, with descriptors within the comparator's
tolerance. The real FFT changed one lifetime from 840 to 841 frames and
is excluded from this comparison. Survival rates and hardware affect speedup.

A separate run of the full 4,096-candidate CMA-ME budget took 118.24 seconds
on 32 CPU workers. It filled 142 of 256 bins, including 24 reaching the full
1,024 steps. This included optimizer updates and checkpoints every 16
generations with plotting and rendering disabled. There is no paired
end-to-end speedup measurement for this run.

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
examples select CPU workers automatically on a multicore CPU and use staged
batches on accelerators. To use the batched path on CPU, pass `++algo.workers=1`.
Set `++algo.staged=false` to request the full reference or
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
