# ADR 0001: design of closed-loop v0.3

Status: the design record, written 8 December 2026 and last edited 14 December 2026, before the freeze.
`docs/PREREGISTRATION.md` governs: where the two differ, the pre-registration is the commitment. This file
is not covered by any hash.

C-MAPSS is simulated by NASA's C-MAPSS engine model. It is not field data.

## 1. The question

v0.2 found that V2L, adaptive conformal inference updated once per ended life, lost lower-bound
coverage when a replacement policy acted on its intervals (pooled Gap_B -0.0767), while V1, calibrated
once, kept it. v0.2's report says the run "does not test which part of the update causes the loss"
and names a v0.3 question: is it the labels the policy hides, the rows the policy lets the method
reach, or the step size?

v0.3 asks two things on the same data, fits, pools and fleet orders as v0.2:

1. **Attribution.** If the learner is given the true label of every row it reached (as if each removed
   part were inspected and its remaining life recorded), does the loss go away? If it does, the cause
   is the censored labels. If it does not, the cause is the selection of rows.
2. **Repair.** Can the update be made aware of the censoring, with no extra data, so that it keeps
   coverage in the closed loop?

## 2. What is reused from v0.2, unchanged

v0.3 depends on `closed-loop-v2` at tag `v0.2.0` (and through it on `closed-loop` at `v0.1.0`). It
imports, and never copies or edits: the data loader and roles, the features and estimator, V1, the
`AdaptiveConformal` class, `life_labels`, `interval_ends`, the bound rule, `life_metrics`,
`unit_coverage`, `pair_loops`, `policy_outcomes`, the betting interval, the t guard, `perc_verdict`,
and v0.1's ledger, hashes and heavy-run guard.

The tuned values are v0.2's: estimator parameters, cap 125, `h` = 5, stratum `m` <= 35, `k` = 20
engines, `R` = 20 orders, `alpha` = 0.10, `gamma` = 0.02, window 500. v0.3 tunes nothing.

**Seeds.** The fits, the calibration draw and the fleet orders use v0.2's seeds, derived by
`closed_loop_v2.seeds.run_seed` from v0.2's frozen pre-registration hash (read from v0.2's ledger
freeze entry, stored in `benchmarks/anchors.json`). New streams (probe draws, the order values are
fed to the betting interval, the block partition) derive from v0.3's own pre-registration hash:
`sha256("closed-loop-v3/seed/{prereg_sha}/{label}")`, first 8 bytes, big-endian, labels `probes`,
`interval-order`, `blocks`.

**Anchors.** Because the fits, pools and orders are v0.2's, v0.3's V1, V2L and V3L rows on the eval
units must reproduce v0.2's published numbers. `benchmarks/anchors.json` stores, from v0.2's tagged
`benchmarks/results.json` (with that file's SHA-256 and v0.2's ledger head): the per-method pooled and
stratum means of closed and open lower-bound coverage, the Gap_B estimates, and the final `alpha_t`
ranges. The full run compares its own V1, V2L and V3L values with them. Registered rule: if any anchor
differs by more than 1e-9 the run records `anchor_mismatch`, and every primary row is labelled
inconclusive, whatever its interval says. The freeze entry records the library versions; v0.2's were
Python 3.12.13, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, and the run uses the same.

## 3. The replay, generalised

v0.2's `replay` hands a method only the censored labels of an ended life. The new arms need more, so
v0.3 has its own `replay3`, which follows v0.2's schedule exactly (docstring of
`closed_loop_v2.replay`) and returns v0.2's `ReplayRun`, so v0.2's metrics apply unchanged.

```python
@dataclass(frozen=True, eq=False)
class LifeObservation:
    life: int                       # index into lives
    end: Literal["replaced", "failed"]
    tau: int                        # last row contributed
    probe: bool                     # True if the policy was switched off for this life
    labels: LifeLabels              # exactly what v0.2's replay would have passed
    truth_status: NDArray[np.int8]  # rows 0..tau: Status.HIT or Status.MISS from the capped truth
    m: NDArray[np.float64]          # rows 0..tau
    s: NDArray[np.float64]
    lo: NDArray[np.float64]         # bounds as issued, rows 0..tau
    hi: NDArray[np.float64]
    cap: float                      # math.inf for an uncapped trajectory

class Method3(Protocol):
    def quantiles(self) -> Quantiles: ...
    def observe(self, obs: LifeObservation) -> None: ...

def replay3(lives, method: Method3, rule: BoundRule | None, *, k: int, order,
            probes: Collection[int] = ()) -> ReplayRun: ...
```

A life whose index is in `probes` is never replaced: it runs to failure and its labels are exact.
With `probes` empty and a method wrapped by `V2Adapter` (which forwards `obs.labels` to a v0.2
method's `observe_life`), `replay3` must equal v0.2's `replay` bit for bit: lives, resolution order,
step count and quantile changes. That equality is a test, on random lives and on dev units.

`truth_status[i]` is `HIT` if `lo[i] <= rul[i] <= hi[i]` and `MISS` otherwise, with `rul` the capped
truth. It is the label an as-found inspection would give. On an observed failure it equals
`labels.status`.

## 4. The arms

Every adaptive arm starts from V1's calibration draw as its pool and `alpha_t = alpha`, updates once
per resolved life with `alpha_t += gamma (alpha - miss)`, and adds one uniformly drawn score to its
pool after an observed failure, exactly as v0.2's `AdaptiveConformal`. They differ only in `miss`.

| Arm | `miss` for an ended life | Role |
|---|---|---|
| V1 | none (static) | anchor |
| V2L | v0.2: mean over rows of known miss; unknown and lower-hit rows count as hits | anchor |
| V3L | v0.2: as V2L, unknown rows left out | anchor |
| VO | mean over rows 0..tau of the true miss (`truth_status`) | attribution |
| VR | mean over rows of the known miss, or its conditional expectation where the row is censored (below) | repair |
| VP | as V2L, but only probe lives update anything; other lives are ignored | secondary |

**VO** is v0.2's own `AdaptiveConformal(rule="naive")` fed `LifeLabels(truth_status, observed_failure,
scores)`. No new update code: it differs from V2L only in the labels.

**VR, redistribution to the right.** For a replaced life, row `i` is known to have lasted `b_i = tau -
i` more cycles, so its capped truth lies in `[min(b_i, cap), cap]`. Where v0.2's label is exact
(`HIT` or `MISS`) VR uses it. Where it is censored, VR replaces the unknown miss indicator by its
conditional expectation under the current pool's score distribution, given what is known. With
`F_lt(x)` the fraction of pool scores below `x`, `F_le(x)` the fraction at or below `x`, and
`a_i = (b_i - m_i) / s_i`, `l_i = (lo_i - m_i) / s_i`, `u_i = (hi_i - m_i) / s_i`:

- denominator `d_i = 1 - F_lt(a_i)`. If `d_i = 0` the pool has no score at or above the censoring
  point and the row is left out of the mean.
- `UNKNOWN` row (`b_i < lo_i`): `e_i = [max(F_lt(l_i) - F_lt(a_i), 0) + up_i] / d_i`.
- `LOWER_HIT` row (`lo_i <= b_i <= hi_i`): `e_i = up_i / d_i`.
- `up_i = 1 - F_le(u_i)`, or 0 when `hi_i >= cap` (the capped truth cannot exceed the cap).
- `e_i` is clipped to `[0, 1]`.

`miss` is the mean of the indicators and the `e_i` over the rows counted; a life with no row counted
changes nothing. This is Efron's redistribution of a censored observation's mass to the right (1967),
with the calibration pool as the reference distribution instead of a self-consistent estimate: the
policy's censoring depends on the predictions, so the independent-censoring condition a
Kaplan-Meier estimate needs does not hold. VR therefore leans on the calibration pool wherever the
policy hides a label, and on the data where it does not. With no censored row (the open loop) VR
equals V2L bit for bit, which is a test.

**VP, probes.** Before each replay, life `u` in order `j` is a probe with probability `epsilon` =
0.05 (the unplanned-failure limit of v0.2's tuning protocol), drawn from `default_rng([seed_probes, j,
u])`. A probe is never replaced. VP updates `alpha_t` and its pool on probe lives only, with the same
`gamma`. It learns from about one life in twenty, so it is close to V1 by construction; it is
reported as a secondary row with its cost (unplanned failures), not as a primary claim.

**Open loop.** With no policy every life fails and every label is exact, so V2L, VO and VR are the
same method there. The run computes the open loop once for them and checks the three are equal.

## 5. Claims

`c(A, loop)` is the per-unit lower-bound coverage of arm `A`, averaged over the `R` orders, as in
v0.2. `Gap_B(A) = c(A, closed) - c(A, open)`, paired by unit. Band 0.03, as in v0.2.

| Claim | Row | Quantity | Win | Loss |
|---|---|---|---|---|
| C3-ORACLE | pooled; stratum | `Gap_B(VO)` | interval inside the band: with true labels the coverage holds | interval wholly outside the band |
| C3-CAUSE | pooled | `c(VO, closed) - c(V2L, closed)` | lower end >= 0.03: censored labels cost at least 0.03 | upper end < 0.03 |
| C3-RTR | pooled; stratum | `Gap_B(VR)` | interval inside the band: the censoring-aware update holds coverage | interval wholly outside the band |

Five primary rows, each at 0.05 / 5 = 0.01. An empty interval is inconclusive. Anything else is
inconclusive. The thesis, stated before the run: the censored labels cause V2L's loss (C3-ORACLE and
C3-CAUSE win), and VR repairs it (C3-RTR wins). A loss is published at the same size as a win.

**Replication rows** (no label): V1, V2L and V3L, pooled and stratum, which must match the anchors.
They are a second read of numbers v0.2 already published and are not new evidence.

**Secondary rows** (0.05, no label):

- VP's `Gap_B` and its unplanned-failure fraction.
- Step size: `Gap_B` of V2L, VO and VR at `gamma` 0.005 and 0.08.
- The decomposition `Gap_B(V2L) = [c(V2L, closed) - c(VO, closed)] + Gap_B(VO)`: censoring, then
  selection.
- The shifted condition (fit and calibrate on FD001 and FD002, evaluate on FD003 and FD004): closed-loop
  `c` of V2L, V3L, VO, VR and VP, each minus V1's.
- Block sensitivity: the eval units split into 10 disjoint blocks by a registered seed, each replayed
  as its own fleet with a fresh learner; a t interval over the 10 block means of `Gap_B` for V2L, VO
  and VR. The blocks' learners share nothing but the fit, so the block means are independent given
  it. The history per learner is a tenth as long, so this is a different quantity from the primary
  rows.
- Policy outcomes, widths, infinite rows and final `alpha_t` ranges for every arm.

## 6. Statistics

As v0.2: a Student-t interval when there are at least 100 units, the values are not all equal and the
kurtosis is at most `n / 50`; otherwise the fixed-sample betting interval. One change: the betting
interval reads its values in a random order drawn from the registered `interval-order` seed (values
taken in unit-key order, then permuted by `default_rng([seed, n]).permutation(n)`), which ADR 0004 of
v0.2 says makes its argument exact for exchangeable values.

The level stays nominal for the adaptive arms: a unit's value depends on the learner's state, which
earlier units moved. The block rows are the check on that.

## 7. What a result can and cannot say

- The eval units were read once by v0.2. v0.3 is their second read. VO, VR and VP had never been run
  on them before the freeze; V1, V2L and V3L had.
- VO needs the truth of rows a real plant would not see unless it inspects what it removes. It is an
  attribution device first.
- Simulated data, one policy, one threshold, one dataset family, no physics feedback: v0.2's limits
  all carry over.

## 8. Layout

```
closed_loop_v3/
  observation.py  LifeObservation, Method3, V2Adapter
  replay.py       replay3
  methods.py      VO, VR, VP and their factories
  blocks.py       the block partition and block replays
  stats.py        the seeded-order interval
  verdicts.py     the three rules and their constants
  seeds.py        v0.3's seed labels; v0.2's seeds through anchors.json
  gate.py         the held-out gate bound to v0.3's ledger and pre-registration
  audit.py        paths, the code hash (closed_loop_v3/ plus benchmarks/run.py)
  report.py       results.json to RESULTS.md and the README block
benchmarks/       run.py (--quick, --freeze, --full, --check), anchors.json, ledger, results
docs/             PREREGISTRATION.md, adr/, REACHABILITY.md
scripts/          reachability.py, make_anchors.py
tests/
```
