# Selecting one organism discovery recipe

Experiment C tests how many distinct, independently surviving behaviors can be found in a fixed amount of time. The [screen](../023_organism_discovery/README.md) used equal initial area. Here we also vary the number of starts and include the cost of validating each crop.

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
