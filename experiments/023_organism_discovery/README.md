# Organism discovery across world sizes

**The screen favored 32 × 128² with full-field Perlin noise spaced at 2R.** This recovered the most successful rules and the most behavior cells on fresh rules. The [follow-up selection](../024_discovery_selection/README.md) sets the gain schedule and tracking horizon for the frozen pipeline. For studying different organisms that emerge together, use one 1024 × 512 field at 2R.

All 40 settings ran on three seeds each, totaling 61,440 rule evaluations and 660,480 source worlds. The table shows the coverage leader for each layout and the small-world pilot control. Entries are per-seed means across 512 rules, of which 256 are fresh. A shared cell measures behavior on a fixed evaluation grid. Several organisms can occupy the same cell.

| Layout | Initializer | Shared cells | Fresh cells | Successful rules | Successful fresh rules | Movers | Seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 × 128² | Pilot | 18.3 | 6.7 | 100.0 | 15.0 | 199.7 | 35.5 |
| 32 × 128² | Full 2R | 23.7 | **9.7** | **137.0** | **26.3** | 184.3 | 31.8 |
| 8 × 256² | Full 2R | 23.3 | 8.0 | 131.7 | 23.3 | 155.0 | 36.4 |
| 2 × 512² | Patches 2R | **24.3** | 7.3 | 106.7 | 22.3 | 39.7 | 43.4 |
| 1 × 1024 × 512 | Patches 2R | **24.3** | 7.7 | 115.0 | 23.7 | 41.3 | 44.5 |

The two large patch layouts tied on coverage. Full 2R at 128² was within 2.8% of their mean and yielded over four times as many coherent movers. Against its own pilot control it gained 3, 9 and 4 shared cells across the three paired seeds, with fewer movers on average. The recipe changes both texture and normalization, so the gain cannot be attributed to spacing alone.

![All 40 configurations with their per-seed counts](summary.png)

This is an equal-area screen. The runs used JAX 0.6.2 on two NVIDIA B200s with one trial per GPU at a time. Elapsed time includes the observation audit, compilation when needed, transfers, CPU work and saving. The two processes shared the host. The timing excludes subsequent analysis. With only three seeds and selection among 40 settings, the small differences near the top need confirmation. The next comparison should keep these five settings, use new rules and gains, and compare at equal elapsed time before changing any production default.

## What changes with world size?

Holding the continuous field at 2R spacing gives the clearest view of the tradeoff. The same total source area produced more simultaneous discoveries in the larger layouts. Independent smaller starts reached more distinct rules. The layout also changes how many gain levels a rule sees in one trial.

| Layout | Shared cells by seed | Successful rules | Successful fresh rules | Worlds with different cells at one step | Of those, nonadjacent cells |
| --- | --- | ---: | ---: | ---: | ---: |
| 32 × 128² | 24, 24, 23 | 137.0 | 26.3 | 4.0 | 0.7 |
| 8 × 256² | 28, 20, 22 | 131.7 | 23.3 | 6.0 | 1.3 |
| 2 × 512² | 26, 25, 19 | 94.7 | 14.7 | 9.3 | 2.3 |
| 1 × 1024 × 512 | 22, 23, 15 | 70.0 | 9.7 | 12.0 | 4.0 |

The last four columns are means per 512-rule trial. Each trial contains 16,384, 4,096, 1,024 or 512 source worlds respectively. A multi-cell world qualifies only when two isolated representatives from **the same source frame** reach different evaluation cells at step 4,096. The last column also excludes adjacent cells to reduce sensitivity to bin boundaries.

![Two simultaneous regions and their distinct isolated trajectories](pair.png)

In the [saved 256² pilot example](reference/pair.npz), seed 501, rule 36 and zero-based start 1, both regions were present at step 48. The source view is rolled vertically so A is visible across its original seam. In the source, the tracker recorded a merger involving B at step 64 and another involving A at 80. Isolating the two regions at step 48 recovered a zero-shift pattern and a mover traveling about 0.30 kernel radii per simulation time unit. Both retained their respective cells at both checkpoints on CPU and GPU. This illustrates independent survival after extraction. It does not establish long-term coexistence in the original world.

## What the audit caught

- Across 668,806 standard proposals, 28,352 reached both isolated checkpoints and qualified as individuals. Another 3,432 localized replays remained unresolved groups or contained multiple terminal regions. The individual count includes copies. Of these individuals, 174 needed a crop larger than 128². None came from a representative with peak intensity at or below 0.1.
- Across the 120 trials, 1,760 worlds produced multiple shared cells at some point. Only 483 had representatives in different cells at exactly the same source step. Requiring nonadjacent bins left 116. Representatives are chosen independently, so these stricter counts are lower bounds on simultaneous discoveries.
- On the same 52 audited rules per trial, step 256 alone recovered 3.23 shared cells on average, four snapshots recovered 5.65, standard tracking recovered 5.97 and dense tracking recovered 6.17. Dense observation added 208 rule–cell visits and missed 113 that standard tracking recovered. Retain the 16-step schedule for the next comparison and keep four snapshots as a cheaper candidate to time.
- The early and late cells differed for 4,154 individuals (14.7%). Summed across trials, the full collection represented 2,150 trial–cell visits. Selecting the first winner per 16 × 16 archive bin retained 1,475 (68.6%). Keep the full collection for analysis.
- In the [zero-shift audit](stationary.csv), all 220 sampled crops survived both checkpoints again. For 19, every site was exactly unchanged during the last 128 updates. The old monotonicity heuristic would have ended 90 replays before step 1,024, including those 19. A measured speed of zero alone is weak evidence for an equilibrium.

The same-frame count and stationarity audit were added during the screen. Snapshot merger exclusions were corrected from the saved event logs. Recomputing the tables preserved every standard discovery count and archive entry.

## A. Calibrate extraction

[Known-pattern controls, contact labels and replay results](reference/README.md) support the periodic Euclidean kernel footprint and a 16-step tracking interval. The extractor recovered 32/32 held-out patterns in all placements, including seams, corners and separated pairs. Four snapshots performed equally well on these controls. Tracking gives an additional way to recover organisms after collisions. In six labeled collisions the combined group failed in isolation and both separated children survived.

The held-out point estimates passed the proposed gates. The sample is small. One held-out pattern split temporarily and three tuning patterns split. Two multipart controls failed in a larger isolation world on GPU. These results leave uncertainty about large and multipart forms.

## B. Compare initial conditions

[The screen](screen.csv) crosses four layouts with ten recipes and three paired seeds, 501–503. Each trial uses the same [512 growth parameter pairs](rules.csv) in single-channel v1 Lenia, with a full FFT, R = 13 and T = 10. The first 256 rules came from successful small-world searches. The other 256 are fresh Latin-hypercube draws over m ∈ [0.1, 0.6] and s ∈ [0, 0.1]. Separate the two cohorts when interpreting performance.

| Starts | Width × height | Source sites per rule |
| ---: | ---: | ---: |
| 32 | 128 × 128 | 524,288 |
| 8 | 256 × 256 | 524,288 |
| 2 | 512 × 512 | 524,288 |
| 1 | 1024 × 512 | 524,288 |

Each layout has a pilot control with its native Perlin spacing, per-world normalization and initial quantization. The other nine recipes share the same random texture across spatial structures at each nominal lattice spacing of R, 2R or 4R. We round the number of lattice nodes on each axis and record the resulting spacing. Fixed 0.1% and 99.9% quantiles come from independent noise samples. Run `JAX_PLATFORMS=cpu python -m leniax.environments` to reproduce those bounds.

- **Full** applies a single amplitude to a continuous field.
- **Envelope** varies amplitude smoothly over a periodic lattice with nodes about 8R apart.
- **Patches** seeds jittered centers on that lattice, with full gain through 2R and a cosine taper to zero at 3R. The four tapers can overlap in 128². We take their maximum and keep the cores separate.

The eight amplitude levels are consecutive groups of four averaged from the 32-point schedule between m and min(1, 3m), excluding the upper endpoint. We balance levels within each cohort, use opposite halves for two starts and rotate the single-start choice by seed. Envelope and patches distribute gains across local nodes. Initial occupied fraction, intensity, mean and standard deviation of growth, and positive-growth fraction help identify differences in effective seeding.

### How a world contributes discoveries

1. Evolve each source through step 512 without whole-world stopping. Observe every 16 steps. A single frame can contain several disconnected regions.
2. Connect sites above 10⁻⁷ separated by less than R on the torus. Preserve the positive halo within reach. Match regions using wrapped overlap after predicted motion, center distance and mass similarity. Splits and mergers create child tracks. A merger followed by separation is labeled as a collision.
3. Keep an isolatable representative with similar mass on consecutive observations, favoring later frames on ties. Require two observations, with an exception for a contact group with multiple parents. Test the separated children independently. Unwrap each axis across a vacant gap of at least R and center the original float32 state with at least R padding in the smallest suitable 128², 256² or 512² crop. Record oversized proposals without truncating them.
4. Advance each crop by 1,024 steps. Continue the exact surviving state another 3,072 steps. At both endpoints require finite, nonempty support with a contiguous empty gap of at least 2R on both axes. A stationary equilibrium can qualify. Keep unresolved mergers and multiple terminal regions separate from the individual count. A localized descendant can differ from its ancestor.
5. Measure 64 frames at stride two from the last 128 steps at each endpoint. Only these measurement clips use 8-bit pixels. Keep all confirmed crops and project individuals onto a passive 16 × 16 compactness × deformation grid with the base preset's ranges. The first confirmed occupant wins ties. Repeated copies cannot increase the count of distinct [shared evaluation cells](../022_behavioral_signals/README.md). This separate grid bins bright area, contour roughness, temporal change and the largest component's share.

For the audit, draw 26 whole rules from each cohort per seed and keep all their starts across all recipes. Compare the standard observations with step 256 alone, four snapshots at 64, 128, 256 and 512, and observations every eight steps through 1,024. Snapshot proposals inherit the standard track's merger exclusions. Identical proposed states at the same observation share a replay. The dense schedule is a sensitivity check. Its representative for the same lineage can change, so either schedule can find cells the other misses.

### Scope and reproduction

This experimental search has **no backward compatibility requirement**. Each world can yield zero, one or many records. There is no single winning start, old checkpoint reader or migration mode. The pilot recipe is an experimental control. The optimizer receives no feedback from this passive archive. Neither MAP-Elites nor CMA-ME changes its production defaults in this study.

Run from the repository root. The [calibration instructions](reference/README.md#reproduce) describe the prerequisite checks. A small CPU example uses just one archived and one fresh rule.

```sh
JAX_PLATFORMS=cpu uv run python -m tools.search_organisms --trial 128x128-pilot-native-501 \
  --per-cohort 1 --batch 1 --workers 2 --output outputs/organism-cpu-smoke
```

A full screen involves 61,440 rule evaluations plus isolated replays. For two accelerator workers, use disjoint shards with a shared result directory. The following commands assume two available GPUs, a large host and a RAM-backed scratch directory. Decrease `--workers` and `--batch` for smaller machines. A batch of 32 can stage eight 2 GiB snapshot files per process. Set OpenBLAS to one thread per worker.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
for shard in 0 1; do
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$((6 + shard)) .venv-gpu/bin/python -m tools.search_organisms \
    --shards 2 --shard "$shard" --batch 32 --workers 72 --scratch /dev/shm --output outputs/organism-discovery &
done
wait
.venv/bin/python -m tools.report_organisms outputs/organism-discovery
```

Omit both shard flags for a single process. Repeat `--trial` to select specific IDs. Completed trial directories are published atomically and skipped on resume. Use a fresh output directory when changing the code or the rule panel. A partial rule panel or missing seed excludes a setting from ranking.

### Reading the comparison

The [per-seed table](runs.csv) contains one record per completed trial. The [summary](summary.csv) ranks settings by mean distinct shared cells per seed. You can regenerate the report from that table without running the simulations. The optional second command uses the full trial folders to check for static equilibria.

```sh
.venv/bin/python -m tools.report_organisms experiments/023_organism_discovery/runs.csv --out outputs/organism-report
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 .venv-gpu/bin/python -m tools.audit_stationary \
  outputs/organism-discovery --out outputs/organism-report/stationary.csv
```

- `cells` counts distinct shared cells among all confirmed individuals. `rule_cells` credits a cell once per rule. `archived_cells` and `fresh_cells` refer to the two source cohorts, which can overlap in behavior.
- `archive_bins` counts occupied passive grid bins. `archive_cells` measures shared cells still represented after first-winner ties. `archive_bins_64` reprojects the same signals onto a 64 × 64 grid.
- `changed` counts individuals whose cell differs between 1,024 and 4,096 steps. `same_cell_coverage` counts cells supported by at least one consistent pair of measurements. Neither count identifies descendants with certainty.
- `stationary` means a confident zero shift over the lag window. A pattern can still change shape. The additional audit uniformly samples one such 128² crop per eligible rule, replays it, measures the largest absolute change at any site in the last 128 updates and independently applies the original stopping checks to the first 1,024 steps.
- `multi_cell_worlds` allows representatives from different times. `same_step_worlds` requires representatives from the same source frame, and `nonadjacent_worlds` also requires a difference of at least two bins along some shared axis. Each counts a source world at most once. The last two counts miss coexisting tracks whose chosen frames differ.
- `audit_pairs` and `dense_pairs` count rule–cell visits in the audited subset. `extra_pairs` occur only under dense observation and `missed_pairs` only under standard observation.

### Inspect a trial

| File | Contents |
| --- | --- |
| `worlds.csv` | Initial statistics and counts of oversize, faint and short-lived proposals by source start, including audit observations. |
| `events.csv` | Step, schedule, parents and children for splits, mergers and collisions. Track IDs are local to a rule, start and schedule. |
| `candidates.csv` | Every replay with its source, position, track membership, isolation size, outcome, endpoint cells and behavior signals. `individual=True` identifies accepted standard tracks. |
| `states.npz` | Initial isolated float32 states keyed by candidate ID, including all confirmed records and up to eight examples per failure reason. |
| `archive.csv` | The first accepted candidate in each compactness × deformation bin. |
| `summary.json` | Trial settings, cohort counts, observation audit, initial statistics and elapsed time. |

A rule ID is the zero-based data row in `rules.csv`. IDs 256–511 correspond to fresh indices 0–255. To replay the first accepted candidate from the CPU example, use the same environment and backend.

```python
from pathlib import Path
import numpy as np
from leniax.discovery import localized, replay
from tools.search_organisms import PANEL, read

folder = Path("outputs/organism-cpu-smoke/128x128-pilot-native-501")
candidate = next(r for r in read(folder / "candidates.csv") if r["individual"] == "True")
rule = read(PANEL / "rules.csv")[int(candidate["rule"])]
params = np.array([[rule["m"], rule["s"]]], dtype=np.float32)
with np.load(folder / "states.npz") as states:
    state = states[candidate["id"]][None]
for steps in (1024, 3072):
    state, clip = replay(state, params, steps)
    print(localized(np.asarray(state[0])))
```

Counts describe exact-state persistence at two horizons. They cannot establish indefinite stability, regeneration from unrelated starts or distinct biological species. Equal source area permits different replay costs. Timing includes compilation, data transfers and CPU work. Selecting a production default still requires a matched-time comparison on held-out rules.
