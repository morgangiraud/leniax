# Leniax release notes

## 0.4.0

### Upgrading from 0.3.0

- **Python 3.12 is required.** Run `make install` from the checkout to sync the development environment. The CPU and GPU launchers also select Python 3.12.
- **Start a new search.** The archive format has changed. The new explorer reads `discovery.json`, `states.npz` and `clips.npz` together. Keep older runs and their self-contained HTML galleries if you want to revisit them. There is no importer for `final.json`.
- **Update custom optimizers.** Pass one list of discoveries per proposed rule to `GridSearch.tell`, in proposal order. Use an empty list for rules with no viable individuals. The retired archive presets and whole-world scoring functions have been removed.

### Organism discovery

Both CMA-ME and MAP-Elites now track regions in 32 independent 128 × 128 worlds per rule. They isolate promising regions and check for localized survival at 1,024 and 4,096 steps. A rule can fill several compactness × deformation bins. Within each bin, the rule that reproduces the behavior across the most distinct starts wins. Groups remain available for inspection.

The interactive explorer plays the recorded scoring clips and shows source worlds, splits, mergers and collisions. Run `make demo` for a small search with both algorithms. Use `make explore` for archive winners or `make explore RUNS=path/to/run ALL=1` to inspect every individual and group.

### Search performance

Across five paired seeds at 256 rules, CMA-ME increased mean verified behavior coverage from 4.0 to 8.8 cells on an independent evaluation grid. MAP-Elites increased from 3.2 to 4.0. Both searches took more than twice as long. In three additional 20-second trials per version after warmup, CMA-ME improved from 5.0 to 6.7 cells and MAP-Elites fell from 5.7 to 3.7.

These are behavior counts for the single-channel base preset. See the [paired evaluation](experiments/025_evolution_search/README.md) for the methodology and individual runs.
