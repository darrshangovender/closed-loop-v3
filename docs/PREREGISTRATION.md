# Pre-registration

Repository: `closed-loop-v3`. The data are NASA's C-MAPSS turbofan trajectories, **simulated by NASA's C-MAPSS model, not field data**.

**How this file becomes binding:**
- `benchmarks/run.py --freeze` hashes it: SHA-256 over the bytes after CRLF becomes LF and trailing spaces are stripped, the rule of `closed_loop.audit.prereg` (v0.1).
- `--freeze` writes the ledger's first `freeze` entry, with that hash, the hash of `benchmarks/anchors.json`, the code hash (`closed_loop_v3/` and `benchmarks/run.py`), the hash of the data manifest and the library versions, which include the versions and code hashes of v0.1 and v0.2. v0.3's code hash does not cover those two packages; they are installed from their published tags.
- Until that entry exists this file binds nothing, and the held-out units cannot be read (`closed_loop_v3/gate.py`).
- Only the first freeze entry counts. A changed document cannot be frozen again to reopen the data.
- The seeds of the new random streams are derived from this file's hash, so they are fixed only once the text is final.

## 1. Claims and what would count against them

v0.2 found that V2L, adaptive conformal inference updated once per ended life, lost lower-bound coverage when a replacement policy acted on its intervals, and that V1, calibrated once, kept it. v0.2 did not test why. v0.3 asks whether the labels the policy hides are the cause, and whether an update that allows for the hidden labels keeps its coverage.

| ID | Question | Quantity | Primary |
|---|---|---|---|
| C3-ORACLE (2 verdicts) | Given the true label of every checkpoint it reached, does online recalibration keep its coverage in the closed loop? | `Gap_B(VO)` = closed-loop minus open-loop lower-bound coverage of VO, paired by unit, pooled and in the decision stratum | yes |
| C3-CAUSE | How much closed-loop coverage do the hidden labels cost? | closed-loop `c^lo` of VO minus that of V2L, paired by unit, pooled | yes |
| C3-RTR (2 verdicts) | Does an update that redistributes each censored label over the calibration scores keep its coverage in the closed loop? | `Gap_B(VR)`, pooled and in the decision stratum | yes |

The thesis, stated before the run: **the censored labels cause V2L's loss, and a censoring-aware update repairs it.**
- **For it:** the C3-ORACLE and C3-RTR intervals inside the band `[-0.03, +0.03]`, and the lower end of the C3-CAUSE interval at or above 0.03.
- **Against it:** a C3-ORACLE or C3-RTR interval wholly outside the band, or the upper end of the C3-CAUSE interval below 0.03.
- **How the five rows combine.** The thesis is supported only if all five primary rows are wins. It is contradicted if any primary row is a loss. Every other pattern is reported as not settled. The report gives each row its own label and no combined line; any sentence about the thesis follows this rule.
- If C3-ORACLE is a loss below the band, the rows the policy lets a method reach are enough to break online recalibration even with perfect labels, and the thesis is wrong about the cause.
- Section 7 states which labels each row can reach at the sizes assumed there.

## 2. Data, roles and counts

- The data, the roles and the counts are v0.2's (its pre-registration, section 2): dev 195, calib 141, eval 373 training units of FD001 to FD004, by a keyed hash of subset and unit number.
- v0.3 reads the 373 eval units. It does not read NASA's 707 test units.
- **This is the second read of the eval units.** v0.2 read them once, on 10 November 2026, and published per-method results for V1, VW, V2L and V3L. VO, VR and VP had never been run on them before this freeze. Everything in v0.3 was built on dev and calib units and on v0.2's published tables.
- **Shifted condition** (secondary): as v0.2, fit on the FD001 and FD002 dev units (89), calibrate on the FD001 and FD002 calib units (80), evaluate on the FD003 and FD004 eval units (182).

## 3. Quantities and levels

Unchanged from v0.2's section 3: every cycle is a checkpoint; the truth is `min(remaining life, 125)`; the interval is `[min(m + s q_lo, 125), min(m + s q_hi, 125)]` at two-sided level 0.90, so the nominal lower-bound coverage is 0.95; the decision stratum is the checkpoints with `m <= 35` cycles. The remaining life at replacement, a cost, is uncapped.

## 4. Methods and fixed values

v0.3 tunes nothing. The estimator, its parameters, `h` = 5, the stratum, `K` = 20 engines, `R` = 20 orders, `alpha` = 0.10, `gamma` = 0.02 and the pool of 500 are v0.2's registered values, read from `benchmarks/anchors.json`.

- **The fits, the calibration draw and the fleet orders are v0.2's.** They use v0.2's seeds (labels `fit-nominal`, `fit-shifted`, `calib-draw`, `orders`, derived from v0.2's frozen pre-registration hash, which `anchors.json` records). So every arm below runs on the same fitted estimator, the same starting pool and the same 20 orders as v0.2's published V1, V2L and V3L.
- **Every adaptive arm** starts with V1's calibration draw as its pool and `alpha_t = alpha`, updates once per resolved life by `alpha_t += gamma (alpha - miss)`, and adds one uniformly drawn score to its pool after an observed failure. The arms differ only in `miss`:

| Arm | `miss` for one ended life |
|---|---|
| V1 | none: the quantiles never change |
| V2L | the mean over its checkpoints of the known miss; `UNKNOWN` and `LOWER_HIT` count as hits (v0.2) |
| V3L | as V2L, with `UNKNOWN` checkpoints left out (v0.2) |
| VO | the mean over the checkpoints it reached of the true miss, `not (lo <= truth <= hi)`, from the capped truth |
| VR | the mean over its checkpoints of the known miss where the label is exact, and of `e_i` where it is censored |
| VP | as V2L, but only probe lives update `alpha_t` or the pool; every other life is ignored |

- **VO** is v0.2's own `AdaptiveConformal` fed the true status of each reached checkpoint. It is what a plant would have if it inspected every part it removed and recorded the remaining life. **VO is an attribution device, not a method to deploy:** it needs the true status of every checkpoint of every part removed, which a plant has only if it can measure the remaining life of what it takes out. A win for VO says where the loss comes from, not what to install.
- **VR, redistribution to the right** (Efron 1967, with the calibration pool as the reference distribution). For a life replaced at `tau`, checkpoint `i` is known to have lasted `b_i = tau - i` more cycles. With `F_lt(x)` the fraction of pool scores below `x`, `F_le(x)` the fraction at or below `x`, `a_i = (b_i - m_i) / s_i`, `l_i = (lo_i - m_i) / s_i` and `u_i = (hi_i - m_i) / s_i`, where `lo_i` and `hi_i` are the bounds as issued:
  - `d_i = 1 - F_lt(a_i)`; a checkpoint with `d_i = 0` is left out of the mean, and a life with no checkpoint counted leaves `alpha_t` unchanged (the pool step after an observed failure still happens);
  - `up_i = 1 - F_le(u_i)`, or 0 when `hi_i >= 125`;
  - `UNKNOWN` checkpoint: `e_i = [max(F_lt(l_i) - F_lt(a_i), 0) + up_i] / d_i`;
  - `LOWER_HIT` checkpoint: `e_i = up_i / d_i`;
  - `e_i` is limited to `[0, 1]`.
  - The pool is the arm's own pool at the moment the life is resolved.
  - VR's reference is the calibration pool, not an estimate from the closed-loop stream: the policy's censoring depends on the predictions, so the independence a Kaplan-Meier estimate needs does not hold. VR therefore relies on the calibration scores wherever the policy hides a label.
- **VP, probes** (secondary). In order `j`, life `u` is a probe when `default_rng([seed_probes, j, u]).random() < 0.05`. A probe is never replaced and runs to failure. 0.05 is the unplanned-failure limit of v0.2's tuning protocol.
- **Open loop.** With no policy every life fails and every label is exact, so V2L, V3L, VO and VR are the same method there. The run computes one open loop for V2L, VO and VR and checks, order by order, that VO and VR equal V2L. V3L's open loop is run separately and is held to v0.2's published numbers by the anchors.
- **Step sizes** (secondary): V2L, VO and VR are also run at `gamma` = 0.005 and 0.08.
- **New seeds:** labels `probes`, `interval-order` and `blocks`, each the first 8 bytes of `sha256("closed-loop-v3/seed/{this file's hash}/{label}")`.

- **Registered values:** the table printed by `python benchmarks/run.py --registered-table`, pasted here verbatim. `--freeze` refuses this document unless that exact table is in it, and the table is recomputed and checked at every `--full`, before any held-out read, and at every `--check`.

<!-- REGISTERED-TABLE:BEGIN -->

| Value | Registered | From |
|---|---|---|
| `k` | 20 | `DESIGN` in `benchmarks/run.py` |
| `r` | 20 | `DESIGN` in `benchmarks/run.py` |
| `stratum_m` | 35.0 | `benchmarks/anchors.json` |
| `alpha` | 0.1 | `DESIGN` in `benchmarks/run.py` |
| `gamma` | 0.02 | `DESIGN` in `benchmarks/run.py` |
| `aci_window` | 500 | `DESIGN` in `benchmarks/run.py` |
| `n_folds` | 5 | `DESIGN` in `benchmarks/run.py` |
| `epsilon` | 0.05 | `DESIGN` in `benchmarks/run.py` |
| `n_blocks` | 10 | `DESIGN` in `benchmarks/run.py` |
| `gamma_variant.0` | 0.005 | `DESIGN` in `benchmarks/run.py` |
| `gamma_variant.1` | 0.08 | `DESIGN` in `benchmarks/run.py` |
| `h` | 5.0 | `benchmarks/anchors.json` |
| `estimator.window` | 50 | `benchmarks/anchors.json` |
| `estimator.cap` | 125.0 | `benchmarks/anchors.json` |
| `estimator.s_min` | 2.0 | `benchmarks/anchors.json` |
| `estimator.max_iter` | 300 | `benchmarks/anchors.json` |
| `estimator.learning_rate` | 0.05 | `benchmarks/anchors.json` |
| `estimator.max_leaf_nodes` | 31 | `benchmarks/anchors.json` |
| `estimator.min_samples_leaf` | 50 | `benchmarks/anchors.json` |
| `BAND` | 0.03 | `closed_loop_v3/verdicts.py` |
| `CAUSE_MARGIN` | 0.03 | `closed_loop_v3/verdicts.py` |
| `N_PRIMARY` | 5 | `closed_loop_v3/verdicts.py` |
| `PRIMARY_ALPHA` | 0.01 | `closed_loop_v3/verdicts.py` |
| `SECONDARY_ALPHA` | 0.05 | `closed_loop_v3/verdicts.py` |
| `ANCHOR_TOL` | 1e-09 | `closed_loop_v3/verdicts.py` |
| `SPREAD_MIN_PAIRS` | 100 | `closed_loop.stats.confseq` (v0.1) |
| `SPREAD_KURTOSIS_DIVISOR` | 50.0 | `closed_loop.stats.confseq` (v0.1) |
| `BET_TRUNCATION` | 0.75 | `closed_loop_v2.stats` (v0.2) |
| `v2_prereg_sha256` | `b10b0ffdc293f53e92d3ec49b67dfcec1aea59e72f5ce44dc088815cc6df8b97` | `benchmarks/anchors.json` |

<!-- REGISTERED-TABLE:END -->

## 5. The replay and the labels

- The schedule, the policy and the labels are v0.2's (its section 5). v0.3's `replay3` follows the same schedule and hands each method, when a life ends, the labels v0.2 would have given it, the true status of each reached checkpoint, the estimates and the bounds as issued.
- With no probe, `replay3` with a v0.2 method gives the same lives, resolution order, step count and final state as v0.2's `replay`. That is tested on random fleets and on dev units.
- **Anchors.** `benchmarks/anchors.json` holds v0.2's published values for V1, V2L and V3L on the eval units, with the SHA-256 of v0.2's `results.json` and v0.2's ledger head. The full run compares its own V1, V2L and V3L values with them. **If any anchor differs by more than 1e-9, or is missing or not a finite number in the run's results, every primary row is labelled inconclusive, whatever its interval says**, and the report shows the differences.

## 6. Metrics

As v0.2: per unit, `c_u^lo` is the lower-bound coverage over the checkpoints the unit contributes, averaged over the 20 orders; `Gap_B` is closed loop minus open loop, paired by unit; the stratum versions use the units with a stratum checkpoint in every order of both loops. Policy outcomes (failures unreplaced, remaining life at replacement, interval widths, infinite bounds) and each adaptive arm's final `alpha_t` range are reported for every arm.

## 7. Statistical method

- **Interval for a mean of per-unit values.** A Student-t interval when there are at least 100 units, the values are not all equal and the kurtosis is at most `n / 50` (v0.1's guard). Otherwise the fixed-sample betting interval of v0.2's ADR 0004. The kurtosis is `m4 / m2^2` with both moments divided by `n` (Pearson's form, 3 for a normal distribution, not the excess form). Every primary row is a paired row, so the guard is applied to the per-unit differences, and `n` is the number of units in the row.
- **One change from v0.2:** the betting interval reads its values in a random order drawn from the `interval-order` seed (unit-key order, then `default_rng([seed, n]).permutation(n)`), instead of v0.2's fixed canonical order. ADR 0004 says a uniformly random order makes its argument exact for values that share a mean and are exchangeable.
- **Level.** Five primary rows, each at 0.05 / 5 = 0.01. Secondary rows are shown at 0.05 and decide nothing.
- **The level is nominal for every primary row.** VO, VR and V2L are adaptive: a unit's value depends on the learner's state, which earlier units moved, so the per-unit values are not independent. The block rows of section 9 are a descriptive sensitivity for that, on a different quantity (ten short histories); no rule lets them change a primary label.
- **Reachability** (dev values resampled to the sizes below, 20 resamples; full record in `docs/REACHABILITY.md`):
  - **C3-ORACLE and C3-RTR, pooled** (n = 373): win at true gap 0, inconclusive at -0.03, loss at -0.08. The smallest uniform shift that gives a loss in every resample is -0.060.
  - **C3-ORACLE and C3-RTR, stratum** (n = 309 assumed): win at true gap 0 (median half-width 0.0229), inconclusive at -0.03, loss at -0.08; the smallest uniform shift that gives a loss in every resample is -0.060. The size of a stratum is known only after the run. 309 is the smallest closed-loop stratum count v0.2 published for this policy on these 373 units (V1 309; V2L and V3L 321); VO's and VR's own counts may differ. The dev quick run keeps only 10 of its 35 units in the stratum, with no spread among them, so these rows test the rule and the size and say little about the stratum's values.
  - **C3-CAUSE** (n = 373, t route): loss at true difference 0 (half-width 0.0011), inconclusive at 0.03, win at 0.08. The smallest shift that gives a win in every resample is 0.040.
  - With the whole shift carried by a tenth of the units, the pooled and stratum rows need -0.070 for a loss in every resample, and C3-CAUSE needs 0.060 for a win.
  - **The five rows are not five independent tests.** VO's and V2L's open loops are the same run, so C3-CAUSE's quantity equals `Gap_B(VO) - Gap_B(V2L)` unit by unit, and v0.2 published `Gap_B(V2L)` = -0.0767 pooled on these units. A pooled C3-ORACLE estimate inside the band therefore puts the C3-CAUSE estimate between about 0.047 and 0.107. The level 0.05 / 5 is conservative for that reason.
  - On dev the shifted condition's closed-loop stratum is empty; v0.2 published 139 to 146 of 182 on the eval units. No shifted stratum row is registered.

## 8. Decision rules (as coded in `closed_loop_v3/verdicts.py`)

- **C3-ORACLE and C3-RTR** (each row): **win** if the interval for `Gap_B` lies inside `[-0.03, +0.03]`; **loss** if it lies wholly above `+0.03` or wholly below `-0.03`; **inconclusive** otherwise.
- **C3-CAUSE:** **win** if the lower end of the interval for the paired difference is at least 0.03; **loss** if its upper end is below 0.03; **inconclusive** otherwise.
- A loss of C3-ORACLE or C3-RTR above `+0.03` means closed-loop coverage rose by more than the band. It is published as a loss of "holds" and read as that, not as lost coverage.
- An empty interval is inconclusive in every rule.
- The anchor rule of section 5 overrides all three.
- A loss is published at the same size as a win.

## 9. Analyses registered in advance but not primary

All at 0.05, with no label:

- **Replication rows.** V1, V2L and V3L, pooled and in the stratum. They repeat numbers v0.2 published and are not new evidence.
- **VP.** `Gap_B(VP)` pooled and in the stratum, with its unplanned-failure fraction.
- **Step size.** `Gap_B` of V2L, VO and VR at `gamma` 0.005 and 0.08, pooled and in the stratum.
- **Decomposition.** `Gap_B(V2L) = [c(V2L, closed) - c(VO, closed)] + Gap_B(VO)`, per unit: the part that goes with the hidden labels, and the part that remains with true labels. The first term is the negative of C3-CAUSE's quantity.
- **Shifted condition.** Closed-loop `c^lo` of V2L, V3L, VO, VR and VP, each minus V1's, paired by unit.
- **Blocks.** The eval units are split into 10 disjoint blocks from the `blocks` seed, sizes differing by at most one. Each block is replayed as its own fleet, with a fresh learner, 20 engines and 20 orders; order `j` of block `b` is `default_rng([orders_seed, b, j]).permutation(n)` with v0.2's `orders` seed, and the `blocks` seed only makes the split. The row is a t interval over the 10 block means of `Gap_B`, for V2L, VO and VR. The blocks' learners share only the fit, so the block means are independent given it. Each learner sees about a tenth of the lives, so this measures a shorter history than the primary rows.
- Policy outcomes, widths, infinite bounds and final `alpha_t` ranges for every arm.

## 10. Exploratory

Anything not listed above, if reported, is marked exploratory in the report. That includes a per-subset breakdown of the primary quantities: no registered code writes one, so if it is reported it is computed after the run from the per-unit values in `results.json`.

## 11. Process

- Built on dev and calib units only, and on v0.2's published results. The eval units are read by `closed_loop_v3/gate.py`, which opens only after the freeze entry and writes a ledger line before each read.
- One full run is planned. **The first completed full run is the registered result.** A later completed run is a rerun: it is listed beside the first, and if its labels differ the first run's labels stand and the difference is published.
- A run that stops before any held-out read (a commit-charge pause, a held lock, a missing data folder) writes no result and is run again. If a run fails after a held-out read, the failure is recorded in the ledger and published, and another run under the same freeze follows if no hashed file has to change. A failure that needs a change to the hashed code ends the study as pre-registered: `--full` refuses a changed code hash, only the first freeze counts, and a new pre-registration would be a further read of the eval units.
- The run uses the library versions v0.2's freeze recorded (Python 3.12.13, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1), so that the anchors can match. The versions are recorded at the freeze and not enforced by the code; a difference that matters shows as an anchor mismatch, which makes every primary row inconclusive.

## 12. What had been seen before the freeze

**Dev-only `--quick` numbers** (`benchmarks/.cache/quick.json`, run 8 Dec 2026 under the shared heavy-run lock, 143 s wall clock). The quick run re-splits the 195 dev units into 103 fit / 57 calib / 35 eval under v0.2's quick keys; shifted condition 47 / 25 / 18. Nothing from the 373 eval units was read.

- **Primary table on dev** (level 0.01; every row inconclusive). The pooled C3-ORACLE estimate was 0.0030 (betting interval -0.1788 to 0.1839), the stratum (n = 10) 0.0000 (-0.4907 to 0.4907); C3-CAUSE pooled 0.0053 (-0.1769 to 0.1857); C3-RTR pooled 0.0028 (-0.1791 to 0.1836), stratum 0.0000 (-0.4907 to 0.4907).
- **V1, V2L, V3L on dev**, nominal condition, per-unit lower-bound coverage: V1 0.9949 open / 0.9919 closed, V2L 0.9886 / 0.9864, V3L 0.9886 / 0.9911; pooled Gap_B's -0.0030, -0.0023 and 0.0024, every betting interval wider than 0.26. **These are not predictions of what the 373 eval units will say**: dev units are a smaller, less stratified set and the betting interval at n = 35 cannot reject a Gap of zero that is 0.18 wide. The quick numbers match v0.2's own `--quick` on the same dev units to within 1e-12 for every arm v0.2 has (V1, V2L, V3L).
- **Shifted condition on dev:** every arm open 0.9987, closed 0.9978 (VP 0.9979); the closed-loop stratum has 0 units on dev. No shifted stratum row is registered.
- **Stage timings on dev** (nominal fit 53 s, shifted fit 37 s, replay stages 30 s in all, blocks 7.7 s). The fit stages are 70% of the time; a real full run on 373 units will spend more time in replay.

**v0.2's published results on the eval units had been seen.** Pooled `Gap_B` of V1 -0.0058, V2L -0.0767 and V3L -0.0592; closed-loop stratum of 309 (V1) and 321 (V2L, V3L) of 373 units. The band of 0.03 is v0.2's. `CAUSE_MARGIN` was set equal to the band with V2L's -0.0767 in view.

**Changes made after dev numbers were seen.** The reachability check of section 7 was built on dev data, and its results are above. No claim, band, margin, level, constant or rule in `verdicts.py` was changed in response, and no hashed code was changed after the quick run of 8 Dec.
- The first version of the section 7 note said, from dev values resampled to 106 units, that the stratum rows could not win. A read-only review on 14 Dec found that 106 was the dev share of the stratum scaled to 373 units, not a size anything registers, and that v0.2 published 309 to 321. `scripts/reachability.py` (outside the code hash) now takes the size from `benchmarks/anchors.json`, and the note was corrected before the freeze.
- The same review led to wording added to this document on 14 Dec: how the five rows combine into the thesis (section 1); VO as an attribution device, and the VR rule for a life with no checkpoint counted (section 4); the kurtosis definition (section 7); the reading of a loss above the band (section 8); the rerun and failure rules (section 11). The wording of the open-loop check, the anchor rule, the block orders and the step-size rows was brought into line with the code. The per-subset breakdown moved to exploratory because no code writes it.
- The rule for combining the five rows was therefore written after v0.2's results and the dev quick numbers had been seen, and before any v0.3 arm had been run on an eval unit. It is the strictest reading of the two bullets it follows.

**Reviews.**
- Diogenes (read-only) reviewed `closed_loop_v3/gate.py` and `benchmarks/run.py`'s `--check` on 8 Dec. Seven findings, all applied with a test: the gate reread the four hashes twice; one error class was recorded as `full-failed` without a held-out read; `--check` missed a `heldout-use` line without an outcome; failed attempts were not published; a README without its markers passed `--check`; v0.1 and v0.2 library hashes were recorded but never compared; six missing tests and one misleading name. The write-up is `research/closed-loop-v3/packet-B.md`.
- Diogenes (read-only) compared this document with the code on 14 Dec, before the freeze: one error (the stratum size in section 7) and the wording gaps listed above. The findings are in `research/closed-loop-v3/prefreeze-review.md`, which is outside this repository.
- Mutation spot check: 30 single-line mutants across verdicts, gate, anchors, the seeded interval and `--check`/`--full`/`--freeze`. 30 killed, 0 survivors. One survivor on the first pass (the gate taking the first ledger entry of any kind as the freeze) was fixed and a regression test added. On 14 Dec, nine mutants of the reachability change were tried and nine were caught.

**Tests at the freeze.** 394 tests. The whole suite ran in one run on 14 Dec 2026 under the heavy-run lock: 394 passed in 527 s. An earlier whole-suite run on 8 Dec gave 384 passed and 1 failed: `test_quick_vs_v2` compared floats bit for bit; its helper was changed to a tolerance of 1e-12 and the test passed. Nine tests were added on 14 Dec with the reachability correction. `ruff check`, `ruff format --check` and `mypy` are clean on the 15 source files.
