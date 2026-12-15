# How behavioral signals change what CMA-ME discovers

This historical experiment used the [pre-integration checkout](https://github.com/morgangiraud/leniax/tree/7485d8cab0176021221ec79d71cd342cf5f15038). Use that revision to reproduce the commands below.

**Open-ended discovery uses compactness × deformation (E6).** It found many movers while retaining a wider variety of shapes and activity than compactness × coherent speed (E4). The available runs leave the relative ranking of density × volume (E1) and E6 open. Only the base CMA-ME preset was tested at these budgets.

## What changed with a larger budget

The 21 pilot runs finished. The larger study stopped with five completed searches and five partial checkpoints out of 15 planned runs. All ten had passed **131,072 candidates**. We compared the winners available by that point in every run. The results below are descriptive means across the listed seeds, with [per-seed measurements at three budgets](checkpoints.csv).

| Search | Seeds | At 1,024 | Shared cells at 16,384 candidates | At 65,536 | At 131,072 | Movers at 131,072 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| E1 · density × volume | 4, 6, 7 | 506.7 | 44.7 | 80.0 | 101.0 | 120.0 |
| E4 · compactness × coherent speed | 4, 5, 7, 8 | 387.3 | 47.5 | 64.0 | 69.5 | 287.3 |
| E6 · compactness × deformation | 5, 6, 8 | 572.7 | 40.3 | 74.7 | 99.7 | 231.3 |

**Matched comparisons at 131,072 candidates** give a clearer picture than the overall means.

- **E1 and E4, seeds 4 and 7.** E1 covered 103 and 102 shared cells versus 70 and 71 for E4. E4 found 284 and 303 coherent movers versus 126 and 117 for E1. The pilot's early coverage advantage for E4 disappeared as the budget grew.
- **E6 and E4, seeds 5 and 8.** E6 covered 101 and 108 cells versus 70 and 67. E4 found 275 and 287 movers versus 218 and 251. E6 added 15 and 12 previously unseen cells in the final quarter versus 1 and 3 for E4.
- **E1 and E6, seed 6 only.** E1 covered 98 cells versus 90 for E6. E6 found 225 movers versus 117 for E1. The low-confidence fraction is higher for E6. Across all three E6 checkpoints 655 of 1,718 winners lacked a reliable translation.

**How the cutoff works.** The archive keeps the first winner of a fitness tie. A winner at the survival cap cannot be displaced. Its initialization key identifies its candidate index in the deterministic random stream. All 5,717 saved full-length entries replayed successfully, and 4,787 were present by the cutoff. Only full-length winners can be recovered this way. The [five completed runs](completed.csv) also have 4,096-step and fresh-start checks, but their seeds do not overlap between axes. Those checks cannot establish which pair is more robust. The stopping point was chosen after seeing the pilot and some longer runs. These data support an engineering choice, with too few matched seeds for a definitive ranking.

![Per-seed results for the seven search representations](pilot.png)

## Pilot results

Each entry is the mean count across three matched seeds. All 3,915 archived winners replayed to 1,024 steps on GPU, and 2,800 reached 4,096. See [per-run counts](pilot.csv). A winner is an archived starting state and rule, so related patterns can contribute multiple entries.

| Search axes | At 1,024 | Shared grid | Movers | At 4,096 | Regenerated |
| --- | ---: | ---: | ---: | ---: | ---: |
| E0 · density × centroid speed | 96.7 | 31.0 | 44.3 | 83.0 | 33.7 |
| E1 · density × volume | 225.7 | 44.3 | 32.3 | 129.7 | 86.3 |
| E2 · density × compactness | **254.3** | 44.7 | 62.3 | 180.7 | 91.3 |
| E3 · volume × anisotropy | 110.7 | 33.0 | 20.7 | 48.7 | 40.0 |
| E4 · compactness × coherent speed | 236.7 | **52.3** | **156.0** | **189.0** | 93.0 |
| E5 · coherent speed × deformation | 159.0 | 38.7 | 124.3 | 135.3 | 68.3 |
| E6 · compactness × deformation | 222.0 | 49.0 | 110.7 | 167.0 | **110.0** |

E4 covered 53, 56 and 48 shared cells on seeds 1, 2 and 3. E1 covered 41, 39 and 53. E4 had the higher mean and lost the third comparison. With only three seeds, these are exploratory results. E4 added only five shared cells across the three runs in the final quarter, compared with 11 for E1 and 10 for E6. Early discovery and sustained discovery can favor different axes.

**Why raw coverage misleads here.** E4 filled 297 cells of its own grid per run on average. E3 filled 1,819, yet its surviving patterns covered only 33 cells on the common grid. E5 is especially constrained because speed becomes unavailable at deformation ≥ 0.2. Both quantities derive from the same correlation.

## Design

The [previous analysis](../021_archive_axes/README.md) found that moving a global centroid can overstate translation and that density and speed were strongly correlated. This experiment varies only the behavior coordinates. All searches keep the base rule family, fitness, stopping heuristics, first-winner tie convention, optimizer and 64 × 64 grid. Each run used one NVIDIA B200, JAX 0.6.2, 16,384 candidates in batches of 256, 32 Perlin starts, a 128 × 128 world and a horizon of 1,024 steps. The GPU was shared at times, so the comparisons use equal candidate budgets. Motion axes cost an extra replay of each candidate's winning start.

**Calibration.** The [launcher](https://github.com/morgangiraud/leniax/blob/7485d8cab0176021221ec79d71cd342cf5f15038/tools/search_signals.py) uses `grid.signal_bounds=auto`. Leniax [derives the raw bounds](https://github.com/morgangiraud/leniax/blob/7485d8cab0176021221ec79d71cd342cf5f15038/leniax/behavior.py) from the selected axes and grid size and saves them with the archive. The [evaluator](https://github.com/morgangiraud/leniax/blob/7485d8cab0176021221ec79d71cd342cf5f15038/leniax/qd.py) scales each signal into [0, 1] and clips outliers before passing features to CMA-ME. This keeps the random-direction emitter on the same scale across axes. Historical presets without this setting retain native units. Density, centroid speed and anisotropy use [0, 1], volume [0, 10] and compactness [0, 1.05]. Coherent speed and deformation use [−1/63, 1] so missing measurements (−1) occupy bin zero and a measured zero occupies bin one.

**Shape.** [Compactness and anisotropy](https://github.com/morgangiraud/leniax/blob/7485d8cab0176021221ec79d71cd342cf5f15038/leniax/shape.py) use circular moments on both periodic coordinates. Compactness divides the effective occupied area by the area of a disk with the same spatial second moment. Anisotropy uses the contrast of the two spatial variances and a mixed term from the two diagonal phase combinations. A band aligned with either diagonal should score near one. Both use the mean of the final 128 valid states, or all valid states for shorter runs.

**Motion.** [The motion measurement](https://github.com/morgangiraud/leniax/blob/7485d8cab0176021221ec79d71cd342cf5f15038/leniax/behavior.py) uses the first longest-lived start and retains up to 32 uncentered 8-bit images at four-step intervals in the final window. After subtracting each frame's mean, it averages normalized circular spatial cross-correlations over pairs 32 steps apart. The peak gives confidence. Deformation is one minus the peak, so it also captures rotation and inconsistent translation. When the peak exceeds 0.8, the magnitude of the best common shift in pixels times T / (32 R) gives speed. Only nonzero confident translations count as movers. Uniform frames are excluded. Too few valid frames leave motion unavailable. The pilot used the first correlation maximum. The implementation now takes the shortest shift among equal peaks within 10⁻⁶ to handle repeated bands. Rechecking all pilot winners changed no motion bin or mover counts.

**Shared grid.** [The scorer](https://github.com/morgangiraud/leniax/blob/7485d8cab0176021221ec79d71cd342cf5f15038/tools/score_signals.py) replays every full-length winner. It quantizes four other properties into eight bins each, giving 4,096 possible cells. The coordinates are square root of mean bright area divided by 10 R² inside the root, log-scaled perimeter² / area from 16 to 1,024, mean relative absolute pixel change over 64 steps, and mean fraction of bright pixels in the largest connected component. The grid is fixed across runs. These properties reflect a choice about what matters and can still correlate with the search axes. A count of shared cells is a proxy for variety.

**Validation.** The scorer extends each winning start to 4,096 steps and separately checks whether any of 32 fresh Perlin starts reach 1,024 for that elite. It splits PRNG key 42 in archive order. Regeneration measures survival and does not require the same behavior to return. The final-quarter count uses the stored initialization keys to recover when a full-length winner was sampled. Full-length ties never replace an earlier winner. This count describes discoveries retained in the archive.

## Reproduction

From the repository root, select an available GPU in a CUDA-enabled Leniax environment. The launcher creates one directory per pair and seed and refuses to overwrite existing runs. Use `--experiments E2 --seeds 1 --budget 128 --batch 16` for a short check. The original historical output directories are unnecessary.

```sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
.venv-gpu/bin/python -m tools.search_signals --device gpu --chunk 256 --output outputs/signals-pilot
.venv-gpu/bin/python -m tools.score_signals --device gpu --batch-size 64 --validate --output outputs/signals-pilot
.venv-gpu/bin/python -m leniax.atlas outputs/signals-pilot --device gpu --batch-size 64
```

The pilot used one visible GPU per process. Open `outputs/signals-pilot/index.html` for the comparison and **Project clips** in a gallery to inspect other axes. The original search bins retain their calibrated coordinates. Clip projections use raw values and exclude missing measurements.

The planned larger comparison uses the two highest mean shared-grid scores among the new pairs plus the E1 baseline, with five new seeds and 16 times the candidate budget. The following commands describe a complete replication. The cutoff command can also score partial runs once each saved archive contains evidence that the cutoff was reached.

```sh
.venv-gpu/bin/python -m tools.search_signals --device gpu --chunk 256 --budget 262144 \
  --experiments E1 E4 E6 --seeds 4 5 6 7 8 --output outputs/signals-validation
.venv-gpu/bin/python -m tools.score_signals --device gpu --cutoff 131072 --batch-size 64 --output outputs/signals-validation
```
