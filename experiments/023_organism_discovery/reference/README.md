# A. Can the extractor recover known organisms?

**Use the periodic Euclidean kernel footprint, detection above 10⁻⁷ and tracking every 16 steps for the screen.** Four snapshots matched tracking on these separated controls. Tracking additionally preserved ancestry through contact. In six of ten labeled collisions with later separation, the merged group failed isolated GPU replay and both children survived alone. Retrying after separation matters.

## What passed

The calibration command also requires at least 95% of the original controls and 95% of the selected crops to pass both isolation checkpoints on the local backend. The larger crop is a sensitivity check.

The [acceptance checks](gates.csv) use the evaluation panel for planted controls and the clearly labeled scenes for contact. Each control must be retrieved in **all** placements. The 95% Wilson intervals count each pattern or contact scene once. Related rules and repeated movers limit independence. These are point-estimate checks with small samples.

| Check | Observed | 95% interval | Target |
| --- | ---: | ---: | ---: |
| Recovery in all placements | 32/32 | 89.3–100% | ≥95% |
| Any apparent split of one planted control | 1/32 | 0.6–15.7% | ≤5% |
| Any merge of distant copies | 0/32 | 0–10.7% | ≤5% |
| Contact events and terminal group count agree | 17/17 | 81.6–100% | ≥95% |

The [method comparison](summary.csv) crosses square distance ≤13 and Euclidean distance <13 with thresholds 10⁻⁷ and 0.1. Faint support within reach of a detected core is restored. All four combinations tied on the scored outcomes. Euclidean reach matches the nonzero kernel footprint. The lower threshold keeps faint proposals available for validation.

| Evaluation class | Step 256 only | Any of 64, 128, 256, 512 | Persistent tracks | Patterns with a split |
| --- | ---: | ---: | ---: | ---: |
| Stationary | 48/48 | 48/48 | 48/48 | 0/8 |
| Moving | 48/48 | 48/48 | 48/48 | 0/8 |
| Deforming | 48/48 | 48/48 | 48/48 | 0/8 |
| Multipart | 42/48 | 48/48 | 48/48 | 1/8 |

All four classes reached 8/8 complete recoveries, with a per-class interval of 67.6–100%. Grouping by source rule gives 27/27 complete recoveries (87.5–100%). The 48 opportunities per class come from translations and copies of eight controls. There were no identity switches. [Pattern-level results](planted.csv) also show the harder tuning panel. Tracking recovered 31/32 patterns, with 3/32 apparent splits. Pooled splits were 4/64 (6.25%), above the 5% target. We count any division of the original support as a possible error, even for real fission. In a separate CPU audit of all four cases, [both separated tracks survived alone](split_tracks.csv). Control 53 was already two independent tracks at the first observation.

## Independent survival and contacts on GPU

- All 64 [source states](sources.csv) survived 1,024 and 4,096 steps in 128². All 64 [distinct selected crops](proposals.csv) across methods passed both checks. Those crops cover 63 sources, with one source sampled at two steps. In [256² replays](persistence.csv), two multipart controls, 17 and 19, died after 1,024. Numerical sensitivity and periodic self-interaction remain possible explanations.
- [Empty, decaying and expanding controls](stress.csv) failed viability. Three actual groups from two 1024 × 512 pilot worlds needed 256² or 512² crops and all failed. Large stable positives remain untested. A synthetic 487-site line exceeded the largest crop after padding and was rejected without truncation.
- An assistant visually [labeled](labels.csv) the first 24 shuffled approaches of opposed movers from both panels using raw images every eight steps, without detector output. Seven scenes were ambiguous. Of the remaining 17, ten later separated, four stayed grouped, and three vanished. The [tracker](contacts.csv) reported 0/10 spurious splits and 0/17 spurious merges on these labels. Every scored case included contact, so distant copies provide the negative merge control. This small visual audit still needs independent human review.
- [Isolated track replay](contact_tracks.csv) passed for 48/48 incoming movers, 4/24 contact groups and 20/20 later separated children. Survival measures localized descendants. It does not establish unchanged morphology, independent species identity or tiebreaks for archive cells.

## Backend sensitivity

CPU and GPU runs used JAX 0.6.2. Detection used the same frozen trajectories and gave identical [gate results](gates.csv). Replaying identical float32 crops for thousands of steps produced several different survival outcomes. Each replay count below requires localization at both step 1,024 and step 4,096.

| Isolated replay | GPU | CPU | Changed outcome on CPU |
| --- | ---: | ---: | --- |
| [Source starts](cpu_persistence.csv) | 64/64 | 63/64 | 19 failed |
| [Selected crops](cpu_proposals.csv) | 64/64 | 63/64 | 17 at step 480 failed |
| [Larger starts](cpu_persistence.csv) | 62/64 | 62/64 | 17 survived, 55 failed |
| [Contact groups](cpu_contact_tracks.csv) | 4/24 | 3/24 | Scene 19 failed |
| [Separated children](cpu_contact_tracks.csv) | 20/20 | 20/20 | None |

On the evaluation panel 31/32 tracked crops survived CPU replay. Requiring **both** the original state and the selected crop to survive on **both** backends gives 30/32. That stricter rate of 93.75% falls below 95%. Long-term survival is backend-sensitive, especially in multipart cases. The command reports failed replays separately and keeps the original planted identities fixed for the extraction checks.

## Reproduce

Run from the repository root with the installed project dependencies. The first command reruns calibration on CPU and writes tables under `outputs/organism-calibration`. The second renders blinded sheets with scene IDs down the left and steps 32–128 across the top.

```sh
JAX_PLATFORMS=cpu python -m tools.calibrate_organisms
JAX_PLATFORMS=cpu python -m tools.calibrate_organisms --blind outputs/organism-calibration/blind
```

The checked-in [controls](controls.npz) contain unquantized float32 starts, frames at steps 16 through 512, and the contact clips. [Large worlds](large.npz) include the original growth parameters. The optional `--pilot outputs/segmentation-large --reference outputs/rebuilt` regenerates fixtures from local pilot artifacts. Check that source and contact IDs still correspond before reusing any labels. Different FFT backends can change long trajectories.

Source rules were divided by pilot rule number into even tuning and odd evaluation panels (21 and 27 distinct rules). The pilot's multipart flag takes priority, followed by undefined coherent speed for deforming, positive speed for moving and zero speed for stationary. We sampled round-robin across rules with seed 2301 and retained the first eight localized controls per stratum. Each must retain a kernel diameter of empty span on both periodic axes. The legacy pilot had already excluded large and faint forms.

Each clip was translated as a whole to put the step-256 peak in the interior, across either seam and across the corner. A double-width torus repeated the same trajectory twice with verified separation at every observation. Labels follow each copy through wrapping. A match requires every positive pixel of one control in a single unmixed region. Persistent tracks need two observations. Equivalent translated crops must agree exactly before sharing a replay. The single-channel v1 model uses R = 13, T = 10 and the original float32 growth parameters.
