# Failed behavioral measurements

We retired six frame statistics after [replaying two single-channel CMA-ME archives](../021_archive_axes/README.md). In these runs they largely repeated another signal, confused redistribution with motion, or changed too much between observations. The evidence is specific to these searches.

For the window comparisons, 590 winners from the density × volume archive and 361 from the density × speed archive survived 1,024 steps on CPU. We compared steps 768–895 with 896–1023. Pairs of numbers below follow that archive order. Correlations are Spearman rank correlations.

| Retired name | What it measured | Why we dropped it |
| --- | --- | --- |
| `growth` | Sum of the positive update field before clipping, divided by R² | It tracked occupied volume closely. Across this and the next two measures, correlations with volume were 0.935–0.979. |
| `growth_volume` | Count of sites with positive growth above 10⁻⁷, divided by R² | It mostly repeated the size signal in `mass_volume`. |
| `potential_volume` | Count of sites with potential above 10⁻⁷, divided by R² | It also tracked volume and depended on the interaction field. |
| `growth_density` | Mean positive growth over growing sites | With bounds [0.50, 0.75] and compactness, it filled 190 fresh bins. Only 24.8% of successful start pairs for a rule shared a bin. Adjacent windows agreed 38.8% and 36.6% of the time, compared with 60.5% and 70.6% for density × volume. |
| `mass_growth_dist` | Distance between the mass centroid and the positive-growth centroid, divided by R | Redistribution among separate bodies can move either centroid. Correlation with centroid speed was 0.852 and 0.516. |
| `mass_angle_speed` | Signed, wrapped change in centroid heading per unit time with a minimum displacement threshold | Opposite turns cancel in the window mean. Between-window correlations were 0.066 and 0.305. |

We also tried **one-step turnover** in the analysis. The sum of absolute pixel changes divided by the combined mass of both frames was almost the inverse of density (−0.993 and −0.994). It never became a search descriptor.

## Current archive

MAP-Elites and CMA-ME use compactness × deformation. The [paired experiments](../022_behavioral_signals/README.md) compare these axes with the retired alternatives. You can still inspect coherent speed in the explorer.

To reproduce a retired calculation, see the [0.3.0 statistics implementation](https://github.com/morgangiraud/leniax/blob/0.3.0/leniax/statistics.py).
