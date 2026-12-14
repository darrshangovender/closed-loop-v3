#!/usr/bin/env python3
"""Can each primary verdict be reached at the registered sizes? (pre-registration section 7)

    python scripts/reachability.py [--input PATH] [--anchors PATH] [--json PATH] [--md PATH]

C-MAPSS is simulated by NASA's C-MAPSS engine model, not field data. Everything here is built from
dev units only: the input is the per-unit values of a ``benchmarks/run.py --quick`` run (evaluation
units from a re-split of the dev units, never a calib, eval or NASA test unit). The input's SHA-256
and code hash are recorded with the results.

For each of the five primary rows the script takes the dev per-unit values, resamples them with
replacement to the registered size and runs the same seeded interval and verdict code the full run
uses (``closed_loop_v3.stats``, ``closed_loop_v3.verdicts``) at the primary level ``0.05 / 5``. The
pooled rows and C3-CAUSE are resampled to 373 units, the number of evaluation units. The stratum
rows are resampled to the stratum size in ``benchmarks/anchors.json``: the smallest of v0.2's
published closed-loop stratum counts for the nominal condition (the anchors
``nominal/*/gap_b/stratum_units``: V1 309, V2L 321, V3L 321, so 309), read from the file and listed
in the output.

The size of a stratum is known only after the run, because it counts the units whose closed-loop
checkpoint still lies inside the stratum. 309 is v0.2's smallest published count for this policy on
these 373 units; VO's and VR's own counts may differ. The dev quick run keeps only 10 of its 35
units in the stratum and says nothing about the size, and with 10 pairs to resample from the dev
stratum rows are thin: their dev mean, sd and kurtosis come from 10 pairs. The rows are:

* **C3-ORACLE** and **C3-RTR**, pooled and stratum: ``Gap_B`` of VO, or of VR. The true gap is set
  to 0, ``-band`` and -0.08 (labels reported), and the smallest drop in steps of 0.01 that gets a
  loss in every resample is found.
* **C3-CAUSE**, pooled: ``c(VO, closed) - c(V2L, closed)``. The true difference is set to 0, the
  margin 0.03 and 0.08, and the smallest difference in steps of 0.01 that gets a win in every
  resample is found.

Shifted inputs are made by lowering one side of each pair (never raising, so nothing is clipped at
1), in two ways: **uniform** (every unit moves by the same amount, floored at 0) and
**concentrated** (the whole shift carried by 10% of the units, floored at 0, so the mean can stop
short of the target; the median mean reached is reported). Each row also gives the dev mean,
standard deviation and kurtosis of the pair differences, whether the t-guard would hold at the
registered size, and the median half-width. A threshold "in every resample" is over ``RESAMPLES``
resamples.
These are made-up inputs for checking the rules and the sizes; they are not results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from closed_loop_v2.stats import Interval, kurtosis
from numpy.typing import NDArray

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:  # run as a script from a source checkout
    sys.path.insert(0, str(REPO))

from closed_loop_v3.stats import paired_interval  # noqa: E402
from closed_loop_v3.verdicts import (  # noqa: E402
    BAND,
    CAUSE_MARGIN,
    PRIMARY_ALPHA,
    cause_verdict,
    holds_verdict,
)

N_EVAL = 373
# v0.2's published closed-loop stratum counts, one anchor per arm (nominal condition, Gap_B rows)
STRATUM_ANCHOR = re.compile(r"^nominal/[^/]+/gap_b/stratum_units$")
ANCHORS = REPO / "benchmarks" / "anchors.json"
RESAMPLES = 20
STEP = 0.01
MAX_SHIFT = 0.5
SEED = 20261208
INTERVAL_SEED = 1  # a fixed interval-order seed: the labels do not depend on which one
CONCENTRATED_SHARE = 0.10
HOLDS_GAPS = (0.0, -BAND, -0.08)
CAUSE_DIFFS = (0.0, CAUSE_MARGIN, 0.08)
QUICK = REPO / "benchmarks" / ".cache" / "quick.json"
OUT_JSON = REPO / "benchmarks" / "reachability.json"
OUT_MD = REPO / "docs" / "REACHABILITY.md"

Pairs = tuple[NDArray[np.float64], NDArray[np.float64]]
Shifter = Callable[[int, NDArray[np.float64], NDArray[np.float64], float], Pairs]


def _vec(values: Sequence[float | None]) -> NDArray[np.float64]:
    return np.array([np.nan if v is None else float(v) for v in values], dtype=np.float64)


def per_unit(quick: dict[str, Any], arm: str, loop: str, key: str) -> NDArray[np.float64]:
    cell = quick["conditions"]["nominal"]["cells"][arm][loop]
    return _vec(cell["per_unit"][key])


def holds_pairs(quick: dict[str, Any], arm: str, row: str) -> Pairs:
    """Closed and open lower-bound coverage of ``arm`` by unit (stratum: kept in both loops)."""
    key = "cover_lo" if row == "pooled" else "stratum_cover_lo"
    a = per_unit(quick, arm, "closed", key)
    b = per_unit(quick, arm, "open", key)
    keep = np.isfinite(a) & np.isfinite(b)
    return a[keep], b[keep]


def cause_pairs(quick: dict[str, Any]) -> Pairs:
    """Closed-loop lower-bound coverage of VO and of V2L, by unit."""
    a = per_unit(quick, "VO", "closed", "cover_lo")
    b = per_unit(quick, "V2L", "closed", "cover_lo")
    keep = np.isfinite(a) & np.isfinite(b)
    return a[keep], b[keep]


def lower_to_mean(a: NDArray[np.float64], b: NDArray[np.float64], target: float) -> Pairs:
    """Move ``mean(a - b)`` to ``target`` by lowering ``a`` (to go down) or ``b`` (to go up).

    Values are only lowered, and floored at 0; with a floor hit the mean misses the target, which
    the caller sees in the interval's estimate.
    """
    shift = target - float(np.mean(a - b))
    if shift < 0:
        return np.maximum(a + shift, 0.0), b.copy()
    return a.copy(), np.maximum(b - shift, 0.0)


def concentrate(
    a: NDArray[np.float64], b: NDArray[np.float64], target: float, carriers: NDArray[np.intp]
) -> Pairs:
    """As ``lower_to_mean``, but only the units at ``carriers`` move, each by the whole shift scaled
    up by ``n / len(carriers)``; floored at 0, so the mean can stop short of ``target``."""
    shift = (target - float(np.mean(a - b))) * a.size / carriers.size
    a2, b2 = a.copy(), b.copy()
    if shift < 0:
        a2[carriers] = np.maximum(a[carriers] + shift, 0.0)
    else:
        b2[carriers] = np.maximum(b[carriers] - shift, 0.0)
    return a2, b2


def resample(pairs: Pairs, n: int, rng: np.random.Generator) -> Pairs:
    idx = rng.integers(0, pairs[0].size, size=n)
    return pairs[0][idx], pairs[1][idx]


def carriers_for(n: int, rng: np.random.Generator) -> NDArray[np.intp]:
    """The units that carry a concentrated shift: ``ceil(share * n)`` of ``n``, without repeats."""
    m = max(1, math.ceil(CONCENTRATED_SHARE * n))
    return np.sort(rng.choice(n, size=m, replace=False)).astype(np.intp)


def shifters(samples: Sequence[Pairs], rng: np.random.Generator) -> dict[str, Shifter]:
    """The two ways of moving resample ``i`` to a target mean difference (fixed carriers per i)."""
    carriers = [carriers_for(a.size, rng) for a, _ in samples]

    def uniform(i: int, a: NDArray[np.float64], b: NDArray[np.float64], target: float) -> Pairs:
        return lower_to_mean(a, b, target)

    def concentrated(
        i: int, a: NDArray[np.float64], b: NDArray[np.float64], target: float
    ) -> Pairs:
        return concentrate(a, b, target, carriers[i])

    return {"uniform": uniform, "concentrated": concentrated}


def _iv(a: NDArray[np.float64], b: NDArray[np.float64]) -> Interval:
    return paired_interval(a, b, lo=0.0, hi=1.0, alpha=PRIMARY_ALPHA, seed=INTERVAL_SEED)


def _half(iv: Interval) -> float:
    return (iv.high - iv.low) / 2.0


def _median_mean(shifted: Sequence[Pairs]) -> float:
    return float(np.median([float(np.mean(a - b)) for a, b in shifted]))


def describe(d: NDArray[np.float64], n_target: int) -> dict[str, Any]:
    k = kurtosis(d)
    return {
        "dev_units": int(d.size),
        "dev_mean": float(d.mean()) if d.size else None,
        "dev_sd": float(d.std(ddof=1)) if d.size > 1 else None,
        "dev_kurtosis": k,
        "n_target": n_target,
        "guard_limit": n_target / 50.0,
        "guard_holds_at_dev_kurtosis": bool(
            n_target >= 100 and k is not None and k <= n_target / 50.0
        ),
    }


def _labels_over(
    samples: Sequence[Pairs], fn: Callable[[NDArray[np.float64], NDArray[np.float64]], str]
) -> dict[str, int]:
    out: dict[str, int] = {}
    for a, b in samples:
        lab = fn(a, b)
        out[lab] = out.get(lab, 0) + 1
    return out


def _holds_label(a: NDArray[np.float64], b: NDArray[np.float64]) -> str:
    return holds_verdict(_iv(a, b))


def _cause_label(a: NDArray[np.float64], b: NDArray[np.float64]) -> str:
    return cause_verdict(_iv(a, b))


def _variant(
    samples: Sequence[Pairs],
    move: Shifter,
    label: Callable[[NDArray[np.float64], NDArray[np.float64]], str],
    targets: Sequence[float],
    sign: float,
    wanted: str,
) -> dict[str, Any]:
    """Labels at each target, and the smallest shift (steps of ``STEP``) that gets ``wanted`` in
    every resample, going in the direction ``sign`` from 0."""

    def shifted(target: float) -> list[Pairs]:
        return [move(i, a, b, target) for i, (a, b) in enumerate(samples)]

    smallest = None
    for i in range(1, int(MAX_SHIFT / STEP) + 1):
        target = sign * STEP * i
        if _labels_over(shifted(target), label).get(wanted, 0) == len(samples):
            smallest = target
            break
    at: dict[str, Any] = {}
    for target in targets:
        got = shifted(target)
        at[f"{target:g}"] = {
            "labels": _labels_over(got, label),
            "median_mean_reached": _median_mean(got),
            "median_half_width": float(np.median([_half(_iv(a, b)) for a, b in got])),
        }
    return {
        "at": at,
        f"smallest_shift_all_{wanted}": smallest,
        "median_mean_reached_at_smallest": (
            None if smallest is None else _median_mean(shifted(smallest))
        ),
    }


def row(
    name: str,
    pairs: Pairs,
    n_target: int,
    rng: np.random.Generator,
    *,
    kind: str,
) -> dict[str, Any]:
    """One primary row; ``kind`` is ``"holds"`` (C3-ORACLE, C3-RTR) or ``"cause"`` (C3-CAUSE)."""
    samples = [resample(pairs, n_target, rng) for _ in range(RESAMPLES)]
    moves = shifters(samples, rng)
    label = _holds_label if kind == "holds" else _cause_label
    targets = HOLDS_GAPS if kind == "holds" else CAUSE_DIFFS
    sign, wanted = (-1.0, "loss") if kind == "holds" else (1.0, "win")
    as_is = [_iv(a, b) for a, b in samples]
    return {
        "row": name,
        "kind": kind,
        **describe(pairs[0] - pairs[1], n_target),
        "median_half_width": float(np.median([_half(x) for x in as_is])),
        "methods_used": sorted({x.method for x in as_is}),
        "labels_as_is": _labels_over(samples, label),
        "uniform": _variant(samples, moves["uniform"], label, targets, sign, wanted),
        "concentrated": _variant(samples, moves["concentrated"], label, targets, sign, wanted),
    }


def input_code_sha256(quick: dict[str, Any]) -> str | None:
    value = quick.get("hashes", {}).get("code_sha256")
    return None if value is None else str(value)


def stratum_size(anchors: dict[str, Any]) -> dict[str, Any]:
    """The size of the stratum rows: the smallest published nominal closed-loop stratum count.

    Reads every anchor whose id is ``nominal/<arm>/gap_b/stratum_units`` (v0.2's published run, the
    same 373 units, policy and orders) and takes the smallest. ``ValueError`` if there is none or a
    value is not a positive whole number.
    """
    found = {
        str(a["id"]): a["value"]
        for a in anchors.get("anchors", [])
        if STRATUM_ANCHOR.match(str(a.get("id", "")))
    }
    if not found:
        raise ValueError("anchors.json has no nominal/<arm>/gap_b/stratum_units anchor")
    for key, value in found.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or value < 1
            or value != int(value)
        ):
            raise ValueError(f"anchor {key} is not a positive whole number: {value!r}")
    counts = {key: int(value) for key, value in sorted(found.items())}
    return {
        "n": min(counts.values()),
        "rule": (
            "smallest published nominal closed-loop stratum count (nominal/*/gap_b/stratum_units)"
        ),
        "anchors_file": "benchmarks/anchors.json",
        "from_anchors": counts,
    }


def reachability(
    quick: dict[str, Any],
    source: str = "benchmarks/.cache/quick.json",
    anchors: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    n_quick = len(quick["conditions"]["nominal"]["eval_units"])
    if anchors is None:
        anchors = json.loads(ANCHORS.read_text(encoding="utf-8"))
    stratum = stratum_size(anchors)
    rows: list[dict[str, Any]] = []
    for claim, arm in (("C3-ORACLE", "VO"), ("C3-RTR", "VR")):
        for part in ("pooled", "stratum"):
            pairs = holds_pairs(quick, arm, part)
            n_target = N_EVAL if part == "pooled" else stratum["n"]
            rows.append(row(f"{claim} Gap_B({arm}), {part}", pairs, n_target, rng, kind="holds"))
    rows.append(
        row(
            "C3-CAUSE c(VO, closed) - c(V2L, closed)", cause_pairs(quick), N_EVAL, rng, kind="cause"
        )
    )
    return {
        "data": "C-MAPSS, simulated by NASA's C-MAPSS model; dev units only (a quick input)",
        "source": source,
        "input_code_sha256": input_code_sha256(quick),
        "quick_eval_units": n_quick,
        "stratum_size": {
            **stratum,
            "dev_stratum_pairs": {
                r["row"]: int(r["dev_units"]) for r in rows if r["row"].endswith("stratum")
            },
        },
        "primary_alpha": PRIMARY_ALPHA,
        "band": BAND,
        "cause_margin": CAUSE_MARGIN,
        "resamples": RESAMPLES,
        "concentrated_share": CONCENTRATED_SHARE,
        "seed": SEED,
        "rows": rows,
    }


def _f(x: float | None, places: int = 4) -> str:
    return "n/a" if x is None else f"{x:.{places}f}"


def _labels(d: dict[str, int]) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(d.items()))


def render_md(rep: dict[str, Any]) -> str:
    share = f"{rep['concentrated_share']:.0%}"
    size = rep["stratum_size"]
    anchors_used = ", ".join(f"{k} = {v}" for k, v in size["from_anchors"].items())
    kept = sorted(set(size["dev_stratum_pairs"].values()))
    pairs_used = " or ".join(str(k) for k in kept)
    lines = [
        "# Reachability of the primary verdicts",
        "",
        "Made-up inputs built from dev units only (C-MAPSS, simulated by NASA's C-MAPSS model). "
        "The per-unit values of a `--quick` run are resampled to the registered size and run "
        "through the full run's interval and verdict code at level "
        f"{rep['primary_alpha']:.6f} (0.05 / 5). These check the rules and the sizes; they are "
        "not results.",
        "",
        f"- Input `{rep['source']}`, SHA-256 `{rep.get('input_sha256', 'n/a')}`; made with code "
        f"hash `{rep['input_code_sha256'] or 'n/a'}`.",
        f"- {rep['quick_eval_units']} dev units' per-unit values, resampled "
        f"{rep['resamples']} times; labels are counts over the resamples.",
        f"- Sizes: the pooled rows and C3-CAUSE use {N_EVAL} units, the evaluation units. The "
        f"stratum rows use {size['n']} units: the {size['rule']} in `{size['anchors_file']}` "
        f"({anchors_used}).",
        "- The size of a stratum is known only after the run. "
        f"{size['n']} is v0.2's smallest published count for this policy on these {N_EVAL} units; "
        "VO's and VR's own counts may differ.",
        f"- The dev quick run keeps only {pairs_used} of its {rep['quick_eval_units']} units in "
        "the stratum and says nothing about the stratum's size. The dev stratum rows resample from "
        "those few pairs, so their dev mean, sd and kurtosis are thin.",
        "",
        "## Rows as the dev values give them",
        "",
        "| row | dev units | dev mean | dev sd | kurtosis | n | guard (n/50) | median half-width "
        "| method | labels |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rep["rows"]:
        lines.append(
            f"| {r['row']} | {r['dev_units']} | {_f(r['dev_mean'])} | {_f(r['dev_sd'])} | "
            f"{_f(r['dev_kurtosis'], 2)} | {r['n_target']} | {r['guard_limit']:.2f} "
            f"({'holds' if r['guard_holds_at_dev_kurtosis'] else 'fails'}) | "
            f"{_f(r['median_half_width'])} | {'/'.join(r['methods_used'])} | "
            f"{_labels(r['labels_as_is'])} |"
        )
    for variant, text in (
        ("uniform", "Uniform shift (every unit moves by the same amount)"),
        ("concentrated", f"Concentrated shift (the whole shift carried by {share} of the units)"),
    ):
        lines += ["", f"## {text}", ""]
        for r in rep["rows"]:
            v = r[variant]
            wanted = "loss" if r["kind"] == "holds" else "win"
            smallest = v[f"smallest_shift_all_{wanted}"]
            lines.append(f"### {r['row']}")
            lines.append("")
            lines.append("| true value | labels | median mean reached | median half-width |")
            lines.append("|---|---|---|---|")
            for target, cell in v["at"].items():
                lines.append(
                    f"| {target} | {_labels(cell['labels'])} | {_f(cell['median_mean_reached'])} "
                    f"| {_f(cell['median_half_width'])} |"
                )
            lines.append("")
            lines.append(
                f"Smallest shift (steps of {STEP:g}) with a {wanted} in every resample: "
                f"{_f(smallest, 3)} (reached {_f(v['median_mean_reached_at_smallest'])})."
            )
            lines.append("")
    return "\n".join(lines)


def _shown(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return path.name


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Reachability of the primary verdicts.")
    parser.add_argument("--input", type=Path, default=QUICK)
    parser.add_argument("--anchors", type=Path, default=ANCHORS, help="sizes the stratum rows")
    parser.add_argument("--json", type=Path, default=OUT_JSON)
    parser.add_argument("--md", type=Path, default=OUT_MD)
    args = parser.parse_args(argv)
    raw = args.input.read_bytes()
    quick = json.loads(raw.decode("utf-8"))
    if quick.get("mode") != "quick":
        print(f"error: {args.input.name} is not a --quick input", file=sys.stderr)
        return 1
    try:
        anchors = json.loads(args.anchors.read_text(encoding="utf-8"))
        rep = reachability(quick, _shown(args.input), anchors)
    except (OSError, ValueError) as exc:
        print(f"error: {args.anchors.name}: {exc}", file=sys.stderr)
        return 1
    rep["input_sha256"] = hashlib.sha256(raw).hexdigest()
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.md.parent.mkdir(parents=True, exist_ok=True)
    args.md.write_text(render_md(rep), encoding="utf-8", newline="\n")
    print(f"wrote {args.json} and {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
