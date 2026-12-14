# Reachability of the primary verdicts

Made-up inputs built from dev units only (C-MAPSS, simulated by NASA's C-MAPSS model). The per-unit values of a `--quick` run are resampled to the registered size and run through the full run's interval and verdict code at level 0.010000 (0.05 / 5). These check the rules and the sizes; they are not results.

- Input `benchmarks/.cache/quick.json`, SHA-256 `83217471aadbcb5e91156d27b10c715110b2a2ba55d668ead611d2000a5e0277`; made with code hash `423710c40a6594c3f5c2c5e9a09afae073c4c1c7e6d63580e677987f131bc274`.
- 35 dev units' per-unit values, resampled 20 times; labels are counts over the resamples.
- Sizes: the pooled rows and C3-CAUSE use 373 units, the evaluation units. The stratum rows use 309 units: the smallest published nominal closed-loop stratum count (nominal/*/gap_b/stratum_units) in `benchmarks/anchors.json` (nominal/V1/gap_b/stratum_units = 309, nominal/V2L/gap_b/stratum_units = 321, nominal/V3L/gap_b/stratum_units = 321).
- The size of a stratum is known only after the run. 309 is v0.2's smallest published count for this policy on these 373 units; VO's and VR's own counts may differ.
- The dev quick run keeps only 10 of its 35 units in the stratum and says nothing about the stratum's size. The dev stratum rows resample from those few pairs, so their dev mean, sd and kurtosis are thin.

## Rows as the dev values give them

| row | dev units | dev mean | dev sd | kurtosis | n | guard (n/50) | median half-width | method | labels |
|---|---|---|---|---|---|---|---|---|---|
| C3-ORACLE Gap_B(VO), pooled | 35 | 0.0030 | 0.0091 | 11.79 | 373 | 7.46 (fails) | 0.0191 | betting | win 20 |
| C3-ORACLE Gap_B(VO), stratum | 10 | 0.0000 | 0.0000 | n/a | 309 | 6.18 (fails) | 0.0229 | betting | win 20 |
| C3-RTR Gap_B(VR), pooled | 35 | 0.0028 | 0.0089 | 12.60 | 373 | 7.46 (fails) | 0.0191 | betting | win 20 |
| C3-RTR Gap_B(VR), stratum | 10 | 0.0000 | 0.0000 | n/a | 309 | 6.18 (fails) | 0.0229 | betting | win 20 |
| C3-CAUSE c(VO, closed) - c(V2L, closed) | 35 | 0.0053 | 0.0081 | 4.59 | 373 | 7.46 (holds) | 0.0011 | t | loss 20 |

## Uniform shift (every unit moves by the same amount)

### C3-ORACLE Gap_B(VO), pooled

| true value | labels | median mean reached | median half-width |
|---|---|---|---|
| 0 | win 20 | -0.0000 | 0.0191 |
| -0.03 | inconclusive 20 | -0.0300 | 0.0191 |
| -0.08 | loss 20 | -0.0800 | 0.0191 |

Smallest shift (steps of 0.01) with a loss in every resample: -0.060 (reached -0.0600).

### C3-ORACLE Gap_B(VO), stratum

| true value | labels | median mean reached | median half-width |
|---|---|---|---|
| 0 | win 20 | 0.0000 | 0.0229 |
| -0.03 | inconclusive 20 | -0.0300 | 0.0229 |
| -0.08 | loss 20 | -0.0800 | 0.0229 |

Smallest shift (steps of 0.01) with a loss in every resample: -0.060 (reached -0.0600).

### C3-RTR Gap_B(VR), pooled

| true value | labels | median mean reached | median half-width |
|---|---|---|---|
| 0 | win 20 | -0.0000 | 0.0191 |
| -0.03 | inconclusive 20 | -0.0300 | 0.0191 |
| -0.08 | loss 20 | -0.0800 | 0.0191 |

Smallest shift (steps of 0.01) with a loss in every resample: -0.060 (reached -0.0600).

### C3-RTR Gap_B(VR), stratum

| true value | labels | median mean reached | median half-width |
|---|---|---|---|
| 0 | win 20 | 0.0000 | 0.0229 |
| -0.03 | inconclusive 20 | -0.0300 | 0.0229 |
| -0.08 | loss 20 | -0.0800 | 0.0229 |

Smallest shift (steps of 0.01) with a loss in every resample: -0.060 (reached -0.0600).

### C3-CAUSE c(VO, closed) - c(V2L, closed)

| true value | labels | median mean reached | median half-width |
|---|---|---|---|
| 0 | loss 20 | -0.0000 | 0.0011 |
| 0.03 | inconclusive 20 | 0.0300 | 0.0011 |
| 0.08 | win 20 | 0.0800 | 0.0011 |

Smallest shift (steps of 0.01) with a win in every resample: 0.040 (reached 0.0400).


## Concentrated shift (the whole shift carried by 10% of the units)

### C3-ORACLE Gap_B(VO), pooled

| true value | labels | median mean reached | median half-width |
|---|---|---|---|
| 0 | win 20 | 0.0000 | 0.0018 |
| -0.03 | inconclusive 20 | -0.0300 | 0.0228 |
| -0.08 | loss 20 | -0.0800 | 0.0441 |

Smallest shift (steps of 0.01) with a loss in every resample: -0.070 (reached -0.0700).

### C3-ORACLE Gap_B(VO), stratum

| true value | labels | median mean reached | median half-width |
|---|---|---|---|
| 0 | win 20 | 0.0000 | 0.0229 |
| -0.03 | inconclusive 20 | -0.0300 | 0.0260 |
| -0.08 | loss 20 | -0.0800 | 0.0478 |

Smallest shift (steps of 0.01) with a loss in every resample: -0.070 (reached -0.0700).

### C3-RTR Gap_B(VR), pooled

| true value | labels | median mean reached | median half-width |
|---|---|---|---|
| 0 | win 20 | -0.0000 | 0.0016 |
| -0.03 | inconclusive 20 | -0.0300 | 0.0227 |
| -0.08 | loss 20 | -0.0800 | 0.0438 |

Smallest shift (steps of 0.01) with a loss in every resample: -0.070 (reached -0.0700).

### C3-RTR Gap_B(VR), stratum

| true value | labels | median mean reached | median half-width |
|---|---|---|---|
| 0 | win 20 | 0.0000 | 0.0229 |
| -0.03 | inconclusive 20 | -0.0300 | 0.0260 |
| -0.08 | loss 20 | -0.0800 | 0.0477 |

Smallest shift (steps of 0.01) with a loss in every resample: -0.070 (reached -0.0700).

### C3-CAUSE c(VO, closed) - c(V2L, closed)

| true value | labels | median mean reached | median half-width |
|---|---|---|---|
| 0 | loss 20 | 0.0000 | 0.0024 |
| 0.03 | inconclusive 20 | 0.0300 | 0.0211 |
| 0.08 | win 20 | 0.0800 | 0.0399 |

Smallest shift (steps of 0.01) with a win in every resample: 0.060 (reached 0.0600).
