# Choosing archive axes for Leniax

This historical experiment used the [pre-integration checkout](https://github.com/morgangiraud/leniax/tree/7485d8cab0176021221ec79d71cd342cf5f15038). Use that revision to reproduce the commands below.

**Density × volume gave the most consistent neighborhoods in the two original archives.** A change in the balance of two stationary masses can look like locomotion. The [follow-up searches](../022_behavioral_signals/README.md) tested motion directly and led to compactness × deformation as the default for open-ended discovery.

![Three projections of the same winners and five example patterns from the two searches](axes.png)

Each point represents a distinct winning start. Color indicates the number of connected bright regions halfway through the saved clip. The gray strip marks the lowest quarter of the density axis. Points above the speed and volume limits sit on the upper edge.

## What the two runs tell us

Both runs used single-channel, single-kernel CMA-ME, the same two growth parameters, seed 1, 262,144 candidates, batches of 256, 32 Perlin starts per candidate, 128 × 128 worlds, R = 13, T = 10 and a 64 × 64 grid. Fitness is the longest valid lifetime. The [evaluator](https://github.com/morgangiraud/leniax/blob/7485d8cab0176021221ec79d71cd342cf5f15038/leniax/qd.py) takes the first tied winner and averages its last 128 valid pre-update frames.

| Search under `outputs/` | Occupied cells | Reached 1,024 | Median speed of survivors | Density vs speed ρ | Density vs volume ρ |
| --- | ---: | ---: | ---: | ---: | ---: |
| V · `search-gpu-U8GrCwgL` · density × volume | 2,835 | 657 | 0.049 | −0.912 | +0.251 |
| S · `search-gpu-fFBxGmrf` · density × speed | 2,253 | 429 | 0.292 | −0.757 | +0.181 |

The two archives contain 1,086 full-length entries. Removing 24 overlaps by decoded rule, random key and winning start leaves **1,062 trajectories from 1,060 rules**. The original two coordinates of every winner agree exactly with the floating-point atlas replay. The third existing measure comes from that replay. New image measurements use the 64 saved 8-bit frames at indices 897, 899, …, 1023.

**The same speed can describe different behavior.** S #1862 scores 0.644 and S #2221 scores 0.599. Over 32 steps the best common translation is 0 pixels for the pair and 24.8 pixels for the glider, with correlations of 0.992 and 0.997. Of 475 distinct trajectories with speed above 0.25, 46 match best at zero shift at all three lags of 16, 32 and 64 steps, each with correlation above 0.8. Of those, 44 have multiple bright regions. This test detects coherent translation. Rotation, oscillation and opposing movements can also produce zero net shift.

**The same bin can hide different shapes.** V #75, #26 and #2399 all fall in density × speed cell (62, 0). Their volumes are 0.97, 6.44 and 1.11. Compactness separates the disk (1.00), band (0.40) and distant pair (0.04) even when two of their volumes are close.

## Comparing the axes on the same trajectories

All rows use 64 × 64 cells. D is density in [0, 1], D′ narrows it to [0.25, 1]. Speed uses [0, 1], volume [0, 10] and compactness [0, 1.05]. The [archive](https://github.com/morgangiraud/leniax/blob/7485d8cab0176021221ec79d71cd342cf5f15038/leniax/map_elites.py) clips outliers into edge cells. For the pooled sample 19 volumes exceed 10 and seven speeds exceed 1.

| Axes | V bins | S bins | Pooled bins | Neighbor gap ↓ | Fresh bins | Same bin across starts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D × speed | 230 | 429 | 486 | 13.86 | 54 | 61.9% |
| D′ × speed | 255 | 397 | 514 | 13.95 | 60 | 59.4% |
| **D × volume** | 657 | 254 | 722 | **7.51** | 123 | **65.0%** |
| **D′ × volume** | 603 | 282 | **732** | 7.54 | 132 | 62.6% |
| D × compactness | 456 | 273 | 584 | 8.89 | 135 | 58.9% |
| **D′ × compactness** | 478 | 293 | 631 | 8.81 | **149** | 56.4% |
| Volume × compactness | 387 | 215 | 482 | 12.32 | 109 | 61.5% |
| Volume × speed | 347 | 317 | 559 | 11.59 | 73 | 63.6% |

**Neighbor gap** asks whether nearby archive coordinates predict similar clips in the other run. For each winner, take the five nearest neighbors in the opposite run by Euclidean distance after scaling both axes to [0, 1]. Exclude the same rule. Measure absolute differences in percentile ranks across six clip properties, then weight the properties and both search directions equally. The units are percentile points. Removing bright area, which favors volume, still gives 8.42 for D × volume, 8.98 for D′ × compactness and 13.52 for D × speed. The choice of properties reflects a mix of morphology and movement. This is a proxy for similarity.

**Fresh bins** use new CPU trajectories. With seed 42, I sampled 32 fresh Perlin starts for each distinct rule. Only **534 of 33,920 starts** reached 1,024 steps. **297 of 1,060 rules** had at least one success. I used the first success per rule for occupancy. The last column uses all 431 unordered pairs of successful starts within the same rule, so rules with more successes carry more weight. A change of cell can reflect a genuinely different outcome. The low regeneration rate makes saving the winning initial state particularly important.

**The interpretation depends on the goal.** D × volume gives the most consistent neighborhoods. D′ × compactness spreads fresh survivors further and captures spatial organization, with lower repeatability across starts. Narrowing D gives a modest gain for volume. No full-length trajectory had density below 0.288, but 237 V and 32 S shorter elites were below 0.25. Narrowing D pushes them into the first column and may lose useful stepping stones. For a first comparison I would keep the full density range as a control.

## What the statistics measure

I replayed every archived winning start on CPU. Of 657 V and 429 S winners, 590 and 361 reached 1,024 again. At 1,280 steps, 543 and 346 remained valid. Backend differences can change a trajectory. The checks below compare windows [768, 896) and [896, 1024) only on CPU replays that reached 1,024. They are separate from the GPU atlas measurements above. All correlations are Spearman rank correlations.

| [Statistic](https://github.com/morgangiraud/leniax/blob/7485d8cab0176021221ec79d71cd342cf5f15038/leniax/statistics.py) | Interpretation and evidence |
| --- | --- |
| `mass_density` | Mean intensity at occupied sites, computed per frame. Stable across windows (ρ = 0.991 V, 0.993 S). |
| `mass_volume` | Number of sites above 10⁻⁷ divided by R². Stable (0.996, 0.994). The stopping rule allows up to 128 consecutive steps above 10. |
| `mass`, `channel_mass` | Total intensity divided by R². Identical here with one channel. Mass follows volume closely (0.951, 0.875). |
| `mass_speed` | Centroid path length per unit time, scaled by R. Useful for historical comparisons, sensitive to redistribution among bodies. |
| `inertia` | Second central mass moment divided by squared mass. Temporally stable (0.989, 0.987), but combines intensity and spatial separation. |

The [failed measurements](../failed_measurements/README.md) record the six retired statistics and the turnover experiment. The current replay script computes only the retained measures.

## Proposed shape signal

For each frame let I be the intensity, M = ΣI and L the world width. For each coordinate u in {x, y}, compute the circular moment zᵤ = Σ I exp(2πiu/L) / M. Then compute

```text
effective area = M² / Σ I²
squared radius = (L / 2π)² (2 − |zₓ|² − |zᵧ|²)
compactness    = effective area / (2π × squared radius)
```

The [shape implementation](https://github.com/morgangiraud/leniax/blob/7485d8cab0176021221ec79d71cd342cf5f15038/leniax/shape.py) guards zero denominators, clips each frame to [0, 1.05] and averages over the window. The ratio is invariant to translation across the world boundary. A small uniform disk scores near one. Widely separated bodies, long filaments and broad bands lower the score. The upper bound is empirical for this world size.

Compactness has weak rank correlation with density (−0.057 V, −0.213 S) and strong CPU window agreement (0.992, 0.984). **All 243 distinct trajectories below 0.20 had multiple bright components at each of four sampled times.** There were 467 multipart trajectories at the midpoint, so the threshold catches only part of that class. Keep it as a continuous descriptor. A hard cutoff could discard interesting interactions.

The component check uses brightness above 0.5, at least 10 pixels and eight-way connectivity across both seams. The six neighborhood properties are largest-component area share, perimeter² / area, bright area, peak correlation at lag 32, translation length at lag 32 and relative pixel change at lag 64. For each lag the motion check averages normalized circular cross-correlations over frame pairs sampled every four steps, then finds the best integer translation.

## Next experiment

1. Keep the existing optimizer and fitness. The [follow-up experiments](../022_behavioral_signals/README.md) use full density bounds to preserve stepping stones and compare size, morphology and movement. For the motion question, record both the lag-32 translation and its correlation as diagnostics. Low correlation makes displacement ambiguous.
2. Record the fraction of surviving patterns that translate coherently, the single-body and multipart counts, and coverage in a common evaluation space. Repeat the fresh-start check separately. Higher occupancy on a search's own axes is expected by construction.
3. Account for [CMA-ME's direction emitter](https://github.com/morgangiraud/leniax/blob/7485d8cab0176021221ec79d71cd342cf5f15038/leniax/cma_me.py). It multiplies its random vector by the domain spans and projects raw features. A full-range move on [0, 10] has 100 times the characteristic weight of a full-range move on [0, 1] in that emitter. A paired MAP-Elites control can help isolate descriptor effects. Both current searches used one seed and retained only final elites, so the counts cannot establish a causal improvement in discovery rate.

This 16-candidate CPU smoke test verifies the narrower density configuration. Use matched full budgets for the actual comparison.

```sh
PYTHONPATH=. JAX_PLATFORMS=cpu .venv/bin/python examples/qd_cmame.py \
  'phenotype=[behaviours.mass_density,behaviours.mass_volume]' \
  'grid.features_domain=[[0.25,1.0],[0.0,10.0]]' 'grid.shape=[64,64]' \
  algo.budget=16 algo.batch_size=16 ++other.atlas=false hydra.job.chdir=true
```

## Reproduce

Run from the repository root with the two original output directories available. The [analysis tool](https://github.com/morgangiraud/leniax/blob/7485d8cab0176021221ec79d71cd342cf5f15038/tools/analyze_archive_axes.py) reads their `cmame/base/atlas.html` files. The optional `--replay` flag also uses `final.json` and runs the CPU checks. The CSV includes the source run and atlas ID for every clip, including overlaps. The scripts leave both searches untouched.

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m tools.analyze_archive_axes \
  --csv outputs/archive_axes.csv --figure experiments/021_archive_axes/axes.png \
  --atlas-dir outputs/signals-atlas --replay
```
