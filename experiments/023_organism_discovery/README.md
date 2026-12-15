# Organism discovery across world sizes

Can we recover more independently viable patterns by changing where and how we seed the same number of sites? We first check whether the extractor recovers known patterns. We then hold it fixed and vary the initial conditions.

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
