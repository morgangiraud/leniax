# Evolutionary search with isolated organisms

Experiment 025 compares MAP-Elites and CMA-ME before and after integrating [organism discovery](../024_discovery_selection/README.md) into their evolutionary feedback.

## Results at 256 proposals

**CMA-ME recovered more distinct behaviors on all five seeds. MAP-Elites had mixed results.** Every one of the 131 retained organisms in the integrated searches passed the independent replay audit. Both algorithms spent more than twice as long per run.

| Optimizer | Evaluator | Occupied bins as saved | Entries with a viable individual | Distinct shared cells | Distinct bins after replay | Wall time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MAP-Elites | Before | 71.2 | 6.2 | 3.2 | 2.8 | 17.13 s |
| MAP-Elites | After | 7.2 | 7.2 | 4.0 | 7.2 | 40.34 s |
| CMA-ME | Before | 79.6 | 5.6 | 4.0 | 4.6 | 15.52 s |
| CMA-ME | After | 19.0 | 19.0 | 8.8 | 19.0 | 36.20 s |

![Paired behavior counts after independent replay and wall times for each seed](comparison.png)

- **CMA-ME** gained 4.8 shared cells on average, with a paired bootstrap interval of +2.8 to +7.2. It averaged 3.4 moving isolates, up from 0.8. On seed 702, one proposal (index 183) won three different bins from starts 0, 1 and 7. These winners reached two shared evaluation cells.
- **MAP-Elites** gained 0.8 cells on average, with an interval of −1.6 to +3.6. It improved on two seeds, tied on one and declined on two. The mean number of moving isolates fell from 1.2 to 0.4. On seed 703, the first generation populated one bin. Across 256 proposals, 218 rules produced 804 confirmed individuals, yet the two final winners shared one evaluation cell. Repeated success can concentrate the search around a narrow set of behaviors.

These runs evaluate the combined changes to initialization, validation, selection and optimizer feedback. They cannot isolate the contribution of any one change. With a fixed rule budget, the increase in cells was smaller than the increase in wall time for both algorithms.

## Design

Each search proposed 256 single-channel v1 rules in batches of 16. Each rule had 32 starts at 128². Both approaches used R = 13, T = 10 and a 16 × 16 compactness × deformation archive. Each algorithm used five paired seeds (701–705), alternating algorithm order between seeds. In total the 20 runs evaluated 5,120 proposals from 163,840 source worlds. The paired seeds control optimizer initialization. Once feedback differs, the rules proposed in later generations can diverge.

- **Before** ran commit `7485d8cab0176021221ec79d71cd342cf5f15038` from a separate checkout. The original evaluator selected one start per rule by whole-world lifetime up to 1,024 steps. Its archive could retain entries that did not reach that horizon.
- **After** uses the frozen initialization, tracks source regions through step 256 and replays isolated individuals to 4,096 steps. A rule can contribute multiple bins. Repeat discovery across distinct starts determines replacement quality.

We timed a fresh command-line process per run on an NVIDIA B200 with GPU-enabled JAX. Elapsed seconds include initialization, compilation, search and saving. The new evaluator used 16 CPU extraction workers. Both disabled gallery generation. The separate archive audit is outside both timings. The comparison matches proposed rules and initialized area. Search times can differ substantially because the new evaluator validates crops during evolution.

## Audit of the retained archive

Count distinct shared behavior cells among independently viable organisms recovered from the final archive. This uses the [evaluation grid](../022_behavioral_signals/README.md), which measures area, contour roughness, change and the largest component's share separately from the two search axes.

1. For each original occupied bin, reconstruct the first winning start from its saved random key and full batch of 32. Include short-lived entries. Track every 16 steps through step 256 and isolate every eligible lineage, even if the original heuristic would have stopped earlier. This deliberately gives the baseline a chance to recover multiple individuals from each retained start.
2. For each new occupied bin, use its winning individual's saved float32 source crop. Exclude groups, discarded candidates and nonwinning records.
3. Replay each crop from scratch in isolation. Require localized survival at 1,024 and 4,096 steps, a single terminal region and no unresolved merger. Measure the late behavior clip. Count repeated cells and bins once, even when several organisms reach them.

In [runs.csv](runs.csv), `native_bins` is occupancy before the audit. `verified_entries` counts entries yielding at least one accepted organism, `isolates` counts all those organisms and `rules` counts distinct float32 growth parameter pairs among the accepted entries. `cells` and `bins` are the distinct shared evaluation cells and compactness × deformation bins from the fresh audit. Their IDs are included. `moving` counts isolates with positive coherent speed and `multipart` counts those with multiple bright components in the sampled clip.

The [summary](summary.csv) gives means by algorithm, the paired difference after minus before and the number of seeds on which the metric increased. For each difference, `low` and `high` are the 2.5th and 97.5th percentiles of the mean over all 3,125 ordered resamples of five paired seeds with replacement. These describe variability within a small panel. They do not establish a universal performance gain or distinct species counts.

## Secondary check at a fixed time

**At 20 seconds of search after the initial generation, CMA-ME retained more shared cells on two seeds and tied on the third. MAP-Elites lost coverage on two seeds and tied on the third.** All 66 retained organisms from the new searches passed the independent audit.

| Optimizer | Evaluator | Mean timed proposals | Shared cells by seed | Mean shared cells | Mean validated bins |
| --- | --- | ---: | --- | ---: | ---: |
| MAP-Elites | Before | 944.0 | 6, 3, 8 | 5.67 | 6.67 |
| MAP-Elites | After | 160.0 | 2, 1, 8 | 3.67 | 9.00 |
| CMA-ME | Before | 1,034.7 | 4, 6, 5 | 5.00 | 8.00 |
| CMA-ME | After | 186.7 | 8, 6, 6 | 6.67 | 13.00 |

The new searches evaluated about one sixth as many proposals in this window. Both algorithms covered more compactness × deformation bins after independent replay. The separate evaluation grid exposed a loss in MAP-Elites diversity that those two search axes alone would have missed. At equal time, mean moving isolates fell from 3.33 to 0.33 for MAP-Elites and from 3.00 to 2.33 for CMA-ME. The new CMA-ME runs recovered 1.33 multipart isolates on average compared with zero before.

We ran another 12 searches on seeds 711–713, rotating the order of the two versions between algorithms and seeds. The same algorithm and archive settings applied. Each run began in a fresh process. The first generation of 16 proposals populated the archive and absorbed initial compilation outside the timer. Its entries still participated in selection and could appear in the final archive. Later compilation, including new shape specializations, counted against the 20-second window.

Timing began immediately after the first optimizer update. We saved a snapshot after each update, kept the last one within 20 seconds and discarded the next generation that overran. The updated pipeline saves crops and clips as it processes each batch, which counts toward elapsed time. We suppressed periodic checkpoints, final export and galleries for both. Each retained snapshot underwent the same independent audit as above.

The [timed trials](timed_runs.csv) report completed proposals after warmup, elapsed time of the last accepted update and the first excluded update, and all intermediate timestamps. Add 16 to `timed_rules` for the full number of proposals behind an archive. The [timed means](timed_summary.csv) cover three seeds per optimizer and version. These short searches show a particular hardware and workload tradeoff.

## Reproduce

Run from the root of the integrated checkout with GPU-enabled JAX. Extract the baseline into an isolated directory. Each phase saves the timing, search logs, archive and audit in an algorithm and seed directory. Use a fresh output directory to repeat the timed runs. Existing complete timings are reused when resuming.

```bash
set -e
before=$(mktemp -d)
git archive 7485d8cab0176021221ec79d71cd342cf5f15038 | tar -x -C "$before"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
out=outputs/evolution-comparison
python -m tools.benchmark_evolution before --source "$before" --output "$out"
python -m tools.benchmark_evolution after --source . --output "$out"
python -m tools.benchmark_evolution report --source "$out" --output "$out/report"

timed=outputs/evolution-time
python -m tools.timed_evolution --before "$before" --output "$timed"
python -m tools.timed_evolution --source "$timed" --output "$timed/report"
```

The timed worker records a dedicated audit snapshot. Its working state and clip banks can include the overrun generation. Only IDs in the last in-budget snapshot enter the audit.

To rebuild the statistics from the recorded panel on CPU, run

```bash
python -m tools.benchmark_evolution report --source experiments/025_evolution_search/runs.csv --output /tmp/evolution-report
python -m tools.timed_evolution --source experiments/025_evolution_search/timed_runs.csv --output /tmp/evolution-report
```
