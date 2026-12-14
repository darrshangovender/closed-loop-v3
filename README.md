# closed-loop v0.3: is it the hidden labels?

[![Licence: MIT](https://img.shields.io/badge/Licence-MIT-yellow.svg)](LICENSE)
[![Data](https://img.shields.io/badge/data-NASA%20C--MAPSS%2C%20simulated-orange)](data/MANIFEST.json)

> A pre-registered follow-up to [closed-loop v0.2](https://github.com/darrshangovender/closed-loop-v2). v0.2 found that an online-recalibrated remaining-life interval lost coverage once a replacement policy acted on it, and did not test why. v0.3 tests one explanation, that the policy hides the labels the learner needs, and one repair. The claims, the rules and how the five rows combine were fixed before the held-out units were read, and a loss is published at the same size as a win.

**C-MAPSS is simulated by NASA's C-MAPSS engine model. It is not field data.** Every result here is about C-MAPSS degradation, not about a real engine fleet.

## Why this exists

A replacement policy acts on a remaining-life interval: it replaces an engine once the lower bound gets low. A replaced engine never shows when it would have failed, so a method that recalibrates on outcomes sees only the outcomes the policy lets happen.

v0.2 measured what that does on NASA's C-MAPSS data. V1, calibrated once, kept its lower-bound coverage when the loop closed. V2L, adaptive conformal inference updated once per ended life, lost 0.0767 of it. v0.2's report says the run "does not test which part of the update causes the loss". Two things change for V2L when the loop closes: the labels of the checkpoints after a replacement are hidden from it, and the policy decides which checkpoints it reaches at all. v0.3 separates the two on the same fitted estimator, the same calibration draw and the same 20 fleet orders as v0.2:

- **VO** is V2L given the true label of every checkpoint it reached. It is an attribution device, not something to deploy: a plant has those labels only if it can measure the remaining life of every part it removes.
- **VR** is V2L with an update that allows for the hidden labels and needs no extra data. Where a label is censored, it uses the label's expected value under the calibration scores (Efron's redistribution to the right).
- **VP** (secondary) makes each life a probe with probability 1 in 20, lets a probe run to failure and learns from probe lives only.

The thesis, stated before the run: the censored labels cause V2L's loss, and a censoring-aware update repairs it.

## Results

There was one full run, on 14 December 2026, after the freeze. Every number below is in the generated block that follows, in [benchmarks/RESULTS.md](benchmarks/RESULTS.md) or, at full precision, in [benchmarks/results.json](benchmarks/results.json). Intervals on the five primary rows are at level 0.01 (0.05 shared over the five rows). Every interval marked secondary, descriptive or "at 0.05" is at level 0.05.

**By the rule registered before the run, the thesis is not settled.** The rule: supported only if all five primary rows are wins, contradicted if any is a loss, not settled otherwise. Three rows are wins, two are inconclusive and none is a loss. In plain terms:

- **The run reproduced v0.2 first.** All 70 anchors, v0.2's published numbers for V1, V2L and V3L on these units, match to within 1e-9. Had one differed, every primary row would have been labelled inconclusive.
- **With true labels, VO's gap stayed inside the band (C3-ORACLE, two wins).** VO's closed-loop minus open-loop lower-bound coverage, paired by unit, was -0.0017 pooled over the 373 evaluation units (interval -0.0208 to 0.0175) and 0.0027 in the decision stratum, 305 units (interval -0.0209 to 0.0263). Both intervals lie inside the band of 0.03 either side of zero. The lower ends are near -0.021, so a loss of that size is not ruled out. VO's closed-loop coverage was 0.9503 against a nominal 0.95, and its closed-loop final `alpha_t` ran from 0.1121 to 0.1436 over the 20 orders, against 0.3485 to 0.3895 for V2L.
- **The hidden labels cost V2L 0.0749 of closed-loop coverage (C3-CAUSE, a win).** The paired difference, VO minus V2L, was 0.0749 (interval 0.0656 to 0.0843), and its lower end is above the registered margin of 0.03. Of V2L's gap of -0.0767, -0.0749 goes with the hidden labels and -0.0017 remains when the labels are true (the decomposition, at the descriptive level; the parts add to -0.0767 before rounding). This row is not independent of the first: VO and V2L share one open loop, so its quantity is VO's gap minus V2L's, and v0.2 had already published V2L's.
- **By point estimate the repair recovered most of the gap, and the run does not show that it holds coverage (C3-RTR, two inconclusive rows).** VR's gap was -0.0154 pooled (interval -0.0343 to 0.0043) and -0.0136 in the stratum, 321 units (interval -0.0365 to 0.0095). Both intervals reach below -0.03, so neither row is a win, and neither lies wholly outside the band, so neither is a loss. VR's closed-loop coverage was 0.9367, against 0.8754 for V2L and 0.9503 for VO. Its estimate is a fifth the size of V2L's (-0.0154 against -0.0767). At the descriptive level of 0.05, which has no registered rule and is nominal for an adaptive arm, its pooled interval, -0.0287 to -0.0014, does not include zero, but its stratum interval at that level (-0.0300 to 0.0030) and both primary intervals do. The run points to a small remaining loss and does not establish one.
- **Probes stayed inside the band, with failures chosen in advance** (secondary, no label). VP's gap was -0.0053 pooled (interval -0.0187 to 0.0085, at 0.05) with closed-loop coverage of 0.9579. 0.0495 of its lives per order ran to failure unreplaced, by design, against 0.0054 for V2L and none for V1, VO or VR.
- **Step size** (secondary, no label). V2L's pooled gap was -0.0235 at `gamma` 0.005 and -0.1172 at 0.08, against -0.0767 at the registered 0.02. VO's was 0.0001 and -0.0022. VR's was -0.0090 and -0.0211.
- **Under a fault mode missing from the calibration data** (secondary, no label), closed-loop lower-bound coverage minus V1's was 0.0048 for VO (interval -0.0226 to 0.0319), -0.0127 for VR (-0.0396 to 0.0151) and -0.0295 for V2L (-0.0562 to -0.0009), over 182 units, at 0.05.
- **What the policy did** (descriptive). In the nominal closed loop no V1, VO or VR unit failed unreplaced; for V2L the fraction was 0.0054 per order. The mean remaining life at replacement, uncapped, was 22.9 cycles for V1, 19.3 for VO, 16.1 for VR and 11.8 for V2L. Mean finite interval width in the closed loop was 31.2 cycles for V1, 29.0 for VO, 25.5 for VR and 19.2 for V2L. V2L replaced engines later and with narrower intervals, and its coverage was lower; the run records these together.
- **Ten short histories** (descriptive, a different quantity). With the evaluation units split into 10 fleets of 37 or 38 engines, each with a fresh learner, the mean gap was -0.0110 for V2L, -0.0032 for VO and -0.0083 for VR. The history per learner is a tenth as long, which may be why the gaps are smaller; the run does not test that.

The level of every primary row is nominal, not proven: the adaptive arms' per-unit values depend on a learner that earlier units moved. "Limitations" says more.

<!-- RESULTS:BEGIN -->

<!-- Generated by benchmarks/run.py from benchmarks/results.json; do not edit between the markers. -->

**C-MAPSS: simulated by NASA's C-MAPSS model, not field data.**

Truth: min(remaining life, 125 cycles). Bounds, scores, coverage and labels are measured against it, and bounds are limited to 125. Remaining life at replacement (the cost) is uncapped.

| Claim | Row | Verdict | Estimate (interval) | Interval rule |
|---|---|---|---|---|
| C3-ORACLE | pooled | win | -0.0017 (-0.0208 to 0.0175) | betting |
| C3-ORACLE | stratum | win | 0.0027 (-0.0209 to 0.0263) | betting |
| C3-CAUSE | pooled | win | 0.0749 (0.0656 to 0.0843) | t |
| C3-RTR | pooled | inconclusive | -0.0154 (-0.0343 to 0.0043) | betting |
| C3-RTR | stratum | inconclusive | -0.0136 (-0.0365 to 0.0095) | betting |

Anchors: 70 of 70 match v0.2's published numbers within 1e-09.

Level 0.01000 for each primary row. Rules, secondary rows and every table: `benchmarks/RESULTS.md`.

<!-- RESULTS:END -->

## How it works

```mermaid
flowchart LR
    A[v0.2, frozen and tagged<br/>estimator, calibration draw,<br/>20 fleet orders, tuned values] --> B[Anchors<br/>70 published numbers<br/>for V1, V2L, V3L]
    A --> R[Replay with observations<br/>open loop and closed loop]
    R --> O[VO: true label of<br/>every checkpoint reached]
    R --> V[VR: censored labels<br/>redistributed over the pool]
    R --> P[VP: probe lives only]
    B --> C{Anchors match<br/>within 1e-9?}
    O --> G[Coverage per eval unit,<br/>closed loop and open loop]
    V --> G
    P --> G
    C --> W[Five verdicts at 0.05 / 5]
    G --> W
```

**What is reused.** The data, the roles (dev 195, calib 141, eval 373 by a keyed hash of subset and unit number), the estimator and its parameters, the truth `min(remaining life, 125 cycles)`, the policy (replace at the first checkpoint whose lower bound is at most `h` = 5 cycles), 20 engines at once, 20 fleet orders, `alpha` 0.10, `gamma` 0.02 and the pool of 500 are v0.2's. They are installed from v0.2's tag and read through `benchmarks/anchors.json`. v0.3 tunes nothing.

**The arms.** Every adaptive arm starts from V1's calibration draw and `alpha_t = alpha`, updates once per ended life by `alpha_t += gamma (alpha - miss)`, and adds one score to its pool after an observed failure. They differ only in `miss`:

| Arm | `miss` for one ended life |
|---|---|
| V1 | none: the quantiles never change |
| V2L | the share of its checkpoints known to be misses; a censored label counts as a hit (v0.2) |
| V3L | as V2L, with checkpoints of unknown outcome left out (v0.2) |
| VO | the share of the checkpoints it reached that truly were misses |
| VR | known misses where the label is exact; where it is censored, its expected value given what is known |
| VP | as V2L, on probe lives only |

**VR's rule.** A life replaced at cycle `tau` is known to have lasted `b = tau - i` more cycles at checkpoint `i`. With the score `r = (truth - m) / s`, that says `r >= a = (b - m) / s`. VR takes the arm's current pool (up to 500 scores, starting as V1's calibration draw) as the distribution of `r` and computes the probability, given `r >= a`, that the truth fell outside the interval as issued. That probability replaces the hit V2L would have counted. The exact formulas are in section 4 of the [pre-registration](docs/PREREGISTRATION.md). With no censored label VR is V2L bit for bit, which the open loop checks in every order.

**The anchor rule.** The run recomputes V1, V2L and V3L and compares 70 numbers with the ones v0.2 published. If any differs by more than 1e-9, every primary row is labelled inconclusive whatever its interval says. A new result therefore counts only on top of an exact reproduction of the old one.

**Claims.** Three primary claims, five verdicts, judged at 0.05 / 5:

| Claim | Question | Rule |
|---|---|---|
| C3-ORACLE (pooled, stratum) | With the true label of every checkpoint it reached, does online recalibration keep its coverage in the closed loop? | win if the interval for the gap lies inside ±0.03; loss if wholly outside |
| C3-CAUSE (pooled) | How much closed-loop coverage do the hidden labels cost? | win if the lower end of VO minus V2L is at least 0.03; loss if the upper end is below it |
| C3-RTR (pooled, stratum) | Does the censoring-aware update keep its coverage in the closed loop? | as C3-ORACLE |

**Statistics.** A mean of per-unit values uses a Student-t interval only when there are at least 100 units, the values are not all equal and the kurtosis is at most `n / 50`. Otherwise it uses v0.2's fixed-sample betting interval, with one change: the values are read in a random order drawn from a registered seed, which v0.2's ADR 0004 says would make its argument exact for independent values that share a mean. The adaptive arms' values are not independent, so their level stays nominal. Secondary rows are shown at 0.05 and decide nothing.

## Reproducing

```bash
git clone https://github.com/darrshangovender/closed-loop-v3 && cd closed-loop-v3
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python benchmarks/run.py --check      # needs no data: the ledger, the hashes, the anchors, RESULTS.md, the README block and every verdict
python benchmarks/run.py --quick      # the whole pipeline on dev units only; needs the C-MAPSS files
```

`pip install -e ".[dev]"` fetches closed-loop v0.1 and v0.2 from GitHub at tags `v0.1.0` and `v0.2.0`.

The repository does not redistribute C-MAPSS and has no fetch script of its own. Clone closed-loop v0.2 and fetch the files with its `scripts/fetch_cmapss.py`, which checks them against the same `data/MANIFEST.json`, and set `CLOSED_LOOP_V2_DATA` to their folder.

`--quick` re-splits the dev units into fit, calibration and evaluation, reads no held-out file and writes its report to `benchmarks/.cache/` under the banner "QUICK RUN, NOT A RESULT". On an old laptop with two cores and four threads, `--quick` took 143 s of wall clock on 8 December (130 s in the pipeline), and the full run took 849 s by its own timer on 14 December (about 883 s of wall clock), with other work running on the same machine.

`python benchmarks/run.py --full` reads the held-out evaluation units and appends to the ledger. The first completed full run is the registered result; a later one is a rerun, listed beside it. [benchmarks/README.md](benchmarks/README.md) lists every mode and exit code.

The freeze recorded Python 3.12.13, numpy 2.5.4, scipy 1.18.1 and scikit-learn 1.9.1, the versions of v0.2's freeze, so that the anchors could match. They are recorded, not enforced: a difference that matters shows as an anchor mismatch.

## Design decisions

**A third repository, with v0.1 and v0.2 left as they are.** Each earlier package's published numbers carry its code hash, so v0.3 imports both by tag and adds its own package, ledger and pre-registration ([ADR 0001](docs/adr/0001-design.md), section 2).

**Reproduce before you extend.** The fits, the calibration draw and the fleet orders come from v0.2's seeds, so V1, V2L and V3L must come out as v0.2 published them. The anchor rule turns that into a condition on every new verdict.

**The calibration pool as VR's reference.** A Kaplan-Meier estimate from the closed-loop stream would need the censoring to be independent of the outcome. Here the policy censors on the prediction, so it is not. VR uses its pool instead, which starts as the calibration scores, and so relies on it wherever the policy hides a label.

**Its own held-out gate.** v0.2's gate is bound to v0.2's ledger. v0.3's gate opens only after v0.3's freeze entry, checks the pre-registration, code, anchors and manifest hashes, and writes a ledger line before each read.

**The stratum size was corrected before the freeze.** The first reachability check sized the stratum rows at 106 units, the dev share scaled up, and concluded they could not win. A read-only review made inside the project found that v0.2 had published 309 to 321 units for this policy. The note was corrected and the check rerun before the freeze. Section 12 of the pre-registration records this and every other change made after dev numbers were seen.

**What the ledger shows.** A published number came from a run whose pre-registration, anchors, code and data-manifest hashes match the freeze, each held-out read is recorded before it happens, and a later edit to a past entry breaks the chain. It does not show that the machine clock was right. C-MAPSS is public, so the held-out rule binds this code's path to the data, not a person with the files. After run 1 the ledger head is `5c359a9e2232fd2bf0f0d8b66c82dba9c83307e08276ad452b1f8f174c9bd0cb`; `python benchmarks/run.py --check --head` with that value also detects a truncated ledger.

## Limitations

- **Simulated data.** The trajectories come from NASA's C-MAPSS engine model. A result here, positive or negative, is about C-MAPSS degradation.
- **A second read.** v0.2 read the 373 evaluation units once and published results for V1, V2L and V3L on them. v0.3 was designed with those numbers in view, including V2L's -0.0767. VO, VR and VP had not been run on an evaluation unit before the freeze.
- **VO is not deployable.** It needs the true status of every checkpoint of every part removed. A win for it says where the loss comes from, not what to install.
- **The five rows are not five independent tests.** C3-CAUSE's quantity is VO's gap minus V2L's, and V2L's was already public. Given a pooled C3-ORACLE estimate inside the band, C3-CAUSE had to land between about 0.047 and 0.107 (V2L's published -0.0767, give or take 0.03).
- **A nominal level.** VO, VR and V2L are adaptive: a unit's value depends on the learner's state, which earlier units moved, so the per-unit values are not independent. The block rows are a descriptive look at that on a different quantity, and no rule lets them change a label.
- **The stratum is chosen by the outcome.** It is the units with a stratum checkpoint in every order of both loops, so which units are in it depends on the policy and the arm (305 for VO, 321 for VR). It is v0.2's definition.
- **The combining rule was written late.** How the five rows combine into one statement about the thesis was written on the day of the freeze, after v0.2's results and the dev numbers had been seen and before any v0.3 arm had run on an evaluation unit. It is the strictest reading of the "for it" and "against it" conditions as first written.
- **No physics feedback, one policy family at one threshold, one dataset family.** v0.2's limits carry over.
- **No outside review.** The reviews before the freeze were made inside the project by AI review agents the author ran (the notes are in `docs/reviews/`). No person outside the project has reviewed the design, the code or the results.

## Project layout

```
closed_loop_v3/
  observation.py  what a method is told when a life ends
  replay.py       the fleet replay with observations and probes
  methods.py      VO, VR and VP
  stats.py        the seeded-order interval
  verdicts.py     the three rules and their constants
  anchors.py      v0.2's published numbers and the comparison
  blocks.py       the block sensitivity
  gate.py         the held-out gate, bound to this repository's ledger
  seeds.py        v0.3's seeds; v0.2's through anchors.json
  audit.py        paths and the code hash
  report.py       results.json to RESULTS.md and the README block
benchmarks/       run.py, anchors, results, ledger, archived runs
data/             MANIFEST.json: the SHA-256 of each C-MAPSS file
docs/             pre-registration, design record, reachability record, review notes
scripts/          make_anchors.py, reachability.py
tests/            the suite
```

## Tests

```bash
pytest tests/ -q
ruff check . && ruff format --check .
mypy
```

Tests marked `data` need the C-MAPSS files (development units only) and are skipped without them. With the files present, the whole suite gave 394 passed in 527 s on that laptop on the day of the freeze. The held-out gate, the anchors, the seeded interval, the verdict rules, the arms and the report have their own tests.

## Data acknowledgement

The NASA data repository asks users to acknowledge it and the donors of the data. The C-MAPSS data are:

- A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation Data Set", NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.
- A. Saxena, K. Goebel, D. Simon and N. Eklund (2008). "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08), Denver, CO.

---

Built by [Darrshan Govender](https://github.com/darrshangovender) · [Agulhas Code](https://agulhascode.co.za)
