# Selecting one organism discovery recipe

**Use 32 independent 128² worlds per rule with full-field Perlin noise at 2R, low gains and tracking every 16 steps through step 256.** This is the frozen recipe for [organism discovery](../../README.md#finding-multiple-organisms-in-one-world). The tracker follows interactions on the torus. It isolates float32 crops and requires independent survival at both 1,024 and 4,096 steps before archiving an individual by compactness and deformation.

Experiment C tests how many distinct, independently surviving behaviors can be found in a fixed amount of time. The [screen](../023_organism_discovery/README.md) used equal initial area. Here we also vary the number of starts and include the cost of validating each crop.

## Results

The two warmed pilot runs on NVIDIA B200 GPUs took 55.45 and 53.67 seconds. Their mean gave every trial a 54.56-second budget. The chart compares this cutoff with the equal-area result. See [all 80 runs](runs.csv) and [per-setting means](summary.csv).

![Shared behavior cells at equal time and area, and time to process equal area](summary.png)

### C1. Amplitude

At equal time, the low schedule on 32 × 128² full fields recovered 27.2 cells per seed, ahead of extremes at 23.2 and uniform at 21.2. The best 8 × 256² and 1024 × 512 alternatives also used low gains, with 23.6 and 18.2 cells. The same small-world recipe led at equal area with 28.0 cells.

Compared with the pilot, the small-world low schedule gained 9, 14, 12, 14 and 7 cells on the five paired seeds. It found successful individuals on 19.6 fresh rules versus 10.4, though fresh-only coverage increased by just one cell on average, from 5.2 to 6.2. Its 127.8 moving individuals fell short of the pilot's 167.0. It recovered 9.8 multipart examples versus 2.8.

### C2. Number of starts

| Starts per rule | Timed cells | Timed successful fresh rules | Equal-area cells | Seconds for equal area |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 26.6 | 19.0 | 28.0 | 64.9 |
| 16 | 24.2 | 18.8 | 25.0 | 58.3 |
| 32 | 27.2 | 19.6 | 28.0 | 55.0 |

Eight and 32 starts were close. At the time cutoff, eight starts led on three seeds, lost on one and tied on one. The 32-start run's 11-cell lead on seed 602 accounted for its higher mean. Both advanced to C3. Each setting used full fields at 128² with low gains and tracked through step 512.

### C3. Tracking and the final choice

| Starts | Source observations | Timed cells | Timed successful fresh rules | Timed movers | Timed multipart | Equal-area cells | Seconds for equal area |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | Track to 512 | 27.2 | 19.6 | 127.8 | 9.8 | 28.0 | 55.0 |
| **32** | **Track to 256** | **32.4** | **23.0** | **204.6** | **16.0** | **27.4** | **32.7** |
| 8 | Track to 512 | 26.6 | 19.0 | 112.6 | 8.4 | 28.0 | 64.9 |
| 8 | Track to 256 | 31.4 | 21.8 | 159.0 | 12.0 | 27.4 | 41.6 |

Both shorter runs were within 5% of the best tracked coverage. The 32-start recipe recovered more fresh rules and reached the same area sooner. Its 35, 33, 31, 33 and 30 timed cells beat the pilot's 16, 21, 13, 14 and 16 on all five seeds. Its passive archive averaged 32.2 occupied bins versus 18.0 for the pilot. Coverage on fresh rules alone was closer at 6.4 versus 5.2 cells.

**The gain from shorter tracking comes from throughput.** The selected run completed 832 rule evaluations per seed, including 320 repeat visits with new starts. At the same source area it covered 27.4 cells versus 28.0 through step 512. Compared with the longer run it missed 1.2 cells and added 0.6, or missed 5.6 and added 4.0 distinct rule–cell pairs per seed. Moving individuals at equal area fell from 139.4 to 133.2. The time saving was 41%.

Four snapshots yielded 45.6 timed cells with 32 starts and 41.4 with eight. At equal area the 32-start control missed 4.4 cells and added 4.4 compared with tracking to 512. It cannot distinguish repeated observations or filter prior unresolved mergers. We retained tracking for lineage and kept this control out of the selection. The larger raw count makes cheaper tracking worth testing separately.

These are selection results on five paired seeds, with the same rules reused across settings. A separate panel remains available for independent confirmation. The findings apply to this single-channel v1 search. They do not establish an optimum across rule families, hardware or optimizers.

## Selection protocol

The [selection panel](rules.csv) contains 256 archived and 256 fresh single-channel v1 rules. Both cohorts are disjoint from the screen. Seeds 601–605 each use a new paired order, shuffling each cohort and interleaving one archived and one fresh rule. A second pass adds 1,000 to the seed and draws fresh starts for the same rules. Repeating a discovery cannot increase shared grid coverage.

1. **C1, amplitude.** Compare full fields at 32 × 128² and 8 × 256² with one 1024 × 512 patch world. Keep Perlin lattice spacing at 2R. Within each layout, hold the underlying texture and patch geometry fixed and vary the allocation of the same eight gains. Include the 32 × 128² pilot as a benchmark.
2. **C2, starts.** Take the highest-scoring 128² full-field gain schedule from C1. Compare 8, 16 and 32 independent starts per rule, reusing the 32-start results. At equal area the 8-start setting visits each rule four times, the 16-start setting twice. At equal time the number completed depends on cost.
3. **C3, extraction.** Take the two leading recipes across C1 and C2, excluding the pilot. Reuse their 512-step tracking runs. Test tracking every 16 steps through step 256 and a four-frame control at steps 64, 128, 256 and 512. In all cases isolate and validate proposals at 1,024 and 4,096 steps. The four-frame control has no track history. It cannot flag unresolved mergers or preserve split and collision events, so it provides a cost and coverage comparison only.

| Gain schedule | Counts per 16 draws, lowest to highest |
| --- | --- |
| Uniform | 2, 2, 2, 2, 2, 2, 2, 2 |
| Low | 4, 4, 2, 2, 1, 1, 1, 1 |
| Extremes | 3, 3, 1, 1, 1, 1, 3, 3 |

The eight levels average successive blocks of four gains on the original 32-point schedule. Eight-start runs use complementary halves of a 16-draw allocation rotated by rule and seed. Patch worlds assign gains among 50 jittered local centers, rotating the remainder across rules. The pilot uses its native spacing, per-world normalization and uniform gain schedule.

### Timing and decision rule

- Run one process per GPU with separate CPU pools. Warm each recipe on seed 599, including all three replay sizes, and record setup time separately. Calibrate one common time budget from the mean time for the warmed pilot to complete the full panel on each GPU using seed 600.
- Time batches of 64 rules from initialization through archive insertion, including device transfers, CPU extraction, replay and scoring. Exclude reporting, disk export and cold compilation. Count only completed batches by the cutoff. Continue until both the time cutoff and the equal-area target have been measured. The target is 512 × 524,288 initial sites.
- Rank on mean distinct [shared evaluation cells](../022_behavioral_signals/README.md) at the time cutoff. Break exact ties with successful fresh rules, then lower equal-area time. For the final freeze, among tracked candidates within 5% of the highest tracked mean, prefer stronger recovery across fresh rules, then lower equal-area time. Check mover and multipart counts and report any regressions. This freezes a candidate for independent confirmation on new rules. The confirmation panel stays untouched.

## Reproduce the comparison

The [run table](runs.csv) records each recipe, seed, device shard, budget, both cuts and the paired extraction differences. To regenerate the chart and means from the table in a checkout, run

```sh
uv run python -m tools.report_selection experiments/024_discovery_selection/runs.csv --out /tmp/selection-report
```

To remeasure the full experiment, run each phase to completion before starting the next. C2 and C3 depend on the rankings measured on your machine. Use a new directory for a different machine, worker count or calibration. An interrupted phase can reuse completed trials in the same directory. The commands below use two GPUs, 64 extraction workers per GPU and a RAM-backed scratch directory. The measured runs used separate CPU affinity sets for the two processes. Each process can stage up to 4 GiB of frames at once.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID
out=outputs/organism-selection
for phase in calibrate gains starts extraction
do
  for shard in 0 1
  do
    CUDA_VISIBLE_DEVICES=$((6 + shard)) python -m tools.select_organisms "$phase" \
      --output "$out" --scratch /dev/shm --workers 64 --shards 2 --shard "$shard" &
    jobs_by_shard[$shard]=$!
  done
  wait "${jobs_by_shard[0]}" || exit 1
  wait "${jobs_by_shard[1]}" || exit 1
done
python -m tools.report_selection "$out" --out "$out/report" --shards 2
```

Use a Python environment with GPU-enabled JAX for that run. A single device can run each phase once with `--shards 1 --shard 0` followed by the report with `--shards 1`. The [calibration table](calibration.csv) retains individual batch times on each device. Timings do not include writing replayable files. For throughput comparisons use the same batch, worker and device configuration across all phases.

## Interpretation

The timed cutoff counts complete 64-rule batches. A small change in elapsed time can add or remove a batch. The equal-area comparison controls the number of initialized sites, while shorter tracking changes how much simulation happens per site. When eight starts use a weighted gain schedule, adding 1,000 to the seed redraws the texture but preserves that rule's half of the 16 gain slots. The halves balance across the panel.

Each successful rule has at least one individual that survives both isolated endpoints. An individual can be a stationary equilibrium. Movers have a positive estimated coherent speed. Multipart is measured from the late clip and differs from the test for interacting groups at the terminal state. The counts can include multiple examples of one behavior. A shared cell measures coverage on the evaluation grid, distinct from a bin in the compactness × deformation archive. Neither count establishes the number of species.
