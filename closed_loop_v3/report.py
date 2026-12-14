"""``results.json`` to text: ``RESULTS.md`` and the README block (as v0.2's ``report``).

Both documents are **pure functions of the parsed ``results.json``**: every number in them is read
from it and printed with a fixed number of decimals (4 for coverages, gaps and quantiles, 1 for
cycles; the difference of an anchor in scientific notation, since it is meant to be tiny).
``benchmarks/run.py --check`` regenerates them and compares them byte for byte with the files on
disk, so a hand-edited number is caught. ``results.json`` holds full precision.

The JSON encoding, the README splice and the absolutes lint are v0.2's (``closed_loop_v2.report``):
infinite numbers are the strings ``"inf"`` and ``"-inf"``, a missing number is ``null``, ``NaN`` is
not written. The text avoids absolutes (``FORBIDDEN``); free text that comes from outside the
report is ignored by the lint. Every generated document says that C-MAPSS is simulated by NASA's
C-MAPSS model and is not field data.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from closed_loop_v2.report import (
    DASH,
    FORBIDDEN,
    MarkerError,
    absolutes_in,
    count,
    data_strings,
    from_json_number,
    ival,
    num,
    readme_block_of,
    rule_of,
    splice_readme,
    table,
    to_json,
)

from closed_loop_v3.verdicts import ANCHOR_MISMATCH_NOTE

__all__ = [
    "DATA_NOTE",
    "FORBIDDEN",
    "QUICK_BANNER",
    "README_BEGIN",
    "README_END",
    "SCHEMA",
    "MarkerError",
    "absolutes_in",
    "data_strings",
    "from_json_number",
    "gamma_key",
    "readme_block_of",
    "render_readme_block",
    "render_results_md",
    "sci",
    "splice_readme",
    "to_json",
]

SCHEMA: Final[str] = "closed-loop-v3/results/1"
DATA_NOTE: Final[str] = "C-MAPSS: simulated by NASA's C-MAPSS model, not field data"
QUICK_BANNER: Final[str] = "QUICK RUN, NOT A RESULT"
README_BEGIN: Final[str] = "<!-- RESULTS:BEGIN -->"
README_END: Final[str] = "<!-- RESULTS:END -->"
ARMS: Final[tuple[str, ...]] = ("V1", "V2L", "V3L", "VO", "VR", "VP")
ADAPTIVE: Final[tuple[str, ...]] = ("V2L", "V3L", "VO", "VR", "VP")
LOOPS: Final[tuple[str, ...]] = ("open", "closed")
CONDITIONS: Final[tuple[str, ...]] = ("nominal", "shifted")
SECONDARY_NOTE: Final[str] = (
    "Secondary rows, at the descriptive level of 0.05. They have no registered rule and decide "
    "nothing."
)


def gamma_key(gamma: float) -> str:
    """The key of a step-size variant in ``results.json`` (``repr``: ``0.005``, ``0.08``)."""
    return repr(float(gamma))


def _short(sha: Any) -> str:
    return DASH if not sha else f"`{str(sha)[:16]}`"


def sci(value: Any) -> str:
    """A tiny difference in scientific notation; ``-`` for a missing one."""
    x = from_json_number(value)
    return DASH if x is None else f"{x:.1e}"


def yes_no(flag: Any) -> str:
    return "yes" if flag else "no"


# ----------------------------------------------------------------------------- sections


def _banner(results: Mapping[str, Any]) -> list[str]:
    if results.get("mode") != "quick":
        return []
    return [
        f"> **{QUICK_BANNER}.** Development units only, re-split by a dev-only hash into fit, "
        "calibration and evaluation sets; no ledger entry and no held-out data. The anchors are "
        "not compared in a quick run. Nothing below is a result; it shows that the pipeline runs.",
        "",
    ]


def _run_lines(results: Mapping[str, Any]) -> list[str]:
    hashes = results.get("hashes", {})
    seeds = results.get("seeds", {})
    v2 = "v0.2's quick key" if seeds.get("v2_key") == "quick" else "v0.2's frozen pre-registration"
    v3 = "the key `quick`" if seeds.get("v3_key") == "quick" else "v0.3's pre-registration hash"
    v2_labels = ", ".join(f"`{x}`" for x in seeds.get("v2_labels", []))
    v3_labels = ", ".join(f"`{x}`" for x in seeds.get("v3_labels", []))
    return [
        f"Mode: {results.get('mode', DASH)}. Pre-registration hash: "
        f"{_short(hashes.get('prereg_sha256'))}. Code hash: {_short(hashes.get('code_sha256'))}. "
        f"Anchors hash: {_short(hashes.get('anchors_sha256'))}. Data manifest hash: "
        f"{_short(hashes.get('manifest_sha256'))}.",
        "",
        f"Seeds for the labels {v2_labels} are derived from {v2}; for {v3_labels} from {v3}. "
        "Their values are not stored.",
        "",
    ]


def _claim_rule_lines(design: Mapping[str, Any]) -> list[str]:
    band = num(design.get("band"))
    margin = num(design.get("cause_margin"))
    return [
        f"- C3-ORACLE and C3-RTR: win if the interval for Gap_B lies inside [-{band}, +{band}]; "
        f"loss if it lies wholly outside (its lower end above +{band} or its upper end below "
        f"-{band}); otherwise inconclusive.",
        f"- C3-CAUSE: win if the lower end of the paired difference c(VO, closed) minus "
        f"c(V2L, closed) is at least {margin}; loss if its upper end is below {margin}; otherwise "
        "inconclusive.",
        "- An empty interval is labelled inconclusive.",
        f"- Anchors: if any of v0.3's V1, V2L and V3L numbers differs from v0.2's published value "
        f"by more than {design.get('anchor_tol')}, every primary row is labelled inconclusive.",
        "",
    ]


def _claim_interval(claim: Mapping[str, Any]) -> Mapping[str, Any] | None:
    ivs = claim.get("intervals", {})
    for key in ("gap", "diff"):
        if key in ivs:
            found: Mapping[str, Any] = ivs[key]
            return found
    return None


def _anchor_summary(results: Mapping[str, Any]) -> str:
    anchors = results.get("anchors", {})
    if not anchors.get("compared"):
        return "Anchors: not compared in this mode."
    rows = anchors.get("rows", [])
    ok = sum(1 for r in rows if r.get("match"))
    tol = anchors.get("tolerance")
    if anchors.get("mismatch"):
        return (
            f"ANCHOR MISMATCH: {len(rows) - ok} of {len(rows)} anchors are out of the tolerance "
            f"{tol}; every primary row is inconclusive by rule."
        )
    return f"Anchors: {ok} of {len(rows)} match v0.2's published numbers within {tol}."


def _verdict_section(results: Mapping[str, Any]) -> list[str]:
    design = results.get("design", {})
    claims = results.get("claims", [])
    primary = [c for c in claims if c.get("primary")]
    secondary = [c for c in claims if not c.get("primary")]
    out = ["## Verdicts", ""]
    out += [
        f"Primary rows are judged at the level {num(design.get('primary_alpha'), 5)} (0.05 over "
        "the five primary rows: two for C3-ORACLE, one for C3-CAUSE, two for C3-RTR). A loss "
        "and an inconclusive result are published with the same prominence as a win. The interval "
        "rule is `t` (Student-t, used only when n is at least 100 and the sample kurtosis is at "
        "most n / 50) or `betting` (the fixed-sample betting interval of v0.2's ADR 0004, valid "
        "at any size for independent values with one mean, fed the values in an order drawn from "
        "the registered `interval-order` seed). The adaptive arms' per-unit values are coupled "
        "through the learner's state, which every earlier unit in the queue has moved, so for "
        "them the stated level is nominal, not proven; the block rows below are the check on "
        "that.",
        "",
        _anchor_summary(results),
        "",
    ]
    rows = []
    for c in primary:
        main = _claim_interval(c)
        rows.append(
            (
                c["claim"],
                c["row"],
                c.get("verdict") or DASH,
                ival(main),
                rule_of(main),
                count(main["n"]) if main else DASH,
            )
        )
    out += table(["Claim", "Row", "Verdict", "Estimate (interval)", "Interval rule", "n"], rows)
    for c in primary:
        if c.get("anchor_mismatch"):
            out += [f"{c['claim']} {c['row']}: {ANCHOR_MISMATCH_NOTE}.", ""]
    out += ["Rules:", ""]
    out += _claim_rule_lines(design)
    if secondary:
        out += ["### Secondary rows", "", SECONDARY_NOTE, ""]
        rows = []
        for c in secondary:
            main = _claim_interval(c)
            rows.append(
                (
                    c["claim"],
                    c["row"],
                    c.get("condition", DASH),
                    ival(main),
                    rule_of(main),
                    count(main["n"]) if main else DASH,
                )
            )
        out += table(
            ["Claim", "Row", "Condition", "Estimate (interval)", "Interval rule", "n"], rows
        )
    return out


def _anchor_section(results: Mapping[str, Any]) -> list[str]:
    anchors = results.get("anchors", {})
    out = ["## Anchors: v0.3 against v0.2's published numbers", ""]
    if not anchors.get("compared"):
        return out + ["Not compared in this mode.", ""]
    src = anchors.get("source", {})
    out += [
        f"v0.2's tagged `benchmarks/results.json` (SHA-256 {_short(src.get('results_sha256'))}, "
        f"ledger head {_short(src.get('ledger_head'))}, pre-registration "
        f"{_short(src.get('prereg_sha256'))}). Each row names the number by its JSON pointer in "
        f"that file; the tolerance is {anchors.get('tolerance')}. A smallest or largest final "
        "alpha_t is taken over the orders.",
        "",
    ]
    rows = []
    for r in anchors.get("rows", []):
        show = count if str(r["id"]).endswith("stratum_units") else num  # unit counts are whole
        rows.append(
            (
                r["id"],
                show(r.get("v3_value")),
                show(r.get("v2_value")),
                sci(r.get("difference")),
                yes_no(r.get("match")),
            )
        )
    out += table(["Anchor", "v0.3", "v0.2 published", "Difference", "Match"], rows)
    out += [_anchor_summary(results), ""]
    return out


def _units_section(results: Mapping[str, Any]) -> list[str]:
    units = results.get("units", {})
    out = ["## Units", ""]
    rows = []
    for cond in CONDITIONS:
        u = units.get(cond)
        if not u:
            continue
        for role in ("fit", "calib", "eval"):
            part = u.get(role, {})
            subsets = ", ".join(f"{s} {n}" for s, n in part.get("by_subset", {}).items())
            rows.append((cond, role, count(part.get("total")), subsets or DASH))
    out += table(["Condition", "Role", "Units", "By subset"], rows)
    out += [
        "The decision stratum is the rows whose shared point estimate m is at most "
        f"{num(results.get('design', {}).get('stratum_m'), 1)} cycles. A unit with no stratum row "
        "in some order is left out of the stratum for that arm and loop; the counts are in the "
        "coverage tables below.",
        "",
    ]
    return out


def _cells_of(results: Mapping[str, Any], cond: str) -> Mapping[str, Any]:
    cells: Mapping[str, Any] = results.get("conditions", {}).get(cond, {}).get("cells", {})
    return cells


def _coverage_section(results: Mapping[str, Any]) -> list[str]:
    out = ["## Lower-bound coverage by arm and loop", ""]
    out += [
        "Per-unit lower-bound coverage c^lo (the share of contributed rows whose truth is at or "
        "above the lower bound), averaged over the orders, then over units with equal weight. "
        "Intervals at the descriptive level 0.05.",
        "",
    ]
    for cond in CONDITIONS:
        cells = _cells_of(results, cond)
        if not cells:
            continue
        rows = []
        for arm in ARMS:
            for loop in LOOPS:
                cell = cells.get(arm, {}).get(loop)
                if cell is None:
                    continue
                rows.append(
                    (
                        arm,
                        loop,
                        ival(cell["coverage_lo"]),
                        rule_of(cell["coverage_lo"]),
                        ival(cell["stratum_coverage_lo"]),
                        f"{count(cell['stratum_units'])} ({count(cell['stratum_excluded'])} out)",
                        count(cell["orders"]),
                    )
                )
        out += [f"### {cond}", ""]
        out += table(
            ["Arm", "Loop", "c^lo", "Rule", "Stratum c^lo", "Stratum units", "Orders"], rows
        )
    out += [
        "V1 keeps its quantiles fixed, so its outcome does not depend on the order; one replay "
        "stands for every order (Orders 1). In the open loop V2L, VO and VR are one method (every "
        "label is exact), so their open-loop rows are the same numbers.",
        "",
    ]
    return out


def _gap_section(results: Mapping[str, Any]) -> list[str]:
    out = ["## Gap_B: closed-loop minus open-loop c^lo, paired by unit", ""]
    rows = []
    for cond in CONDITIONS:
        c = results.get("conditions", {}).get(cond)
        if not c:
            continue
        for arm in ARMS:
            g = c.get("gap_b", {}).get(arm)
            if g is None:
                continue
            rows.append(
                (
                    cond,
                    arm,
                    ival(g["pooled"]),
                    rule_of(g["pooled"]),
                    ival(g["stratum"]),
                    rule_of(g["stratum"]),
                    f"{count(g['stratum_units'])} ({count(g['stratum_dropped'])} out)",
                )
            )
    out += table(["Condition", "Arm", "Pooled", "Rule", "Stratum", "Rule", "Stratum units"], rows)
    out += [
        "Intervals at the descriptive level 0.05; the primary rows above use the primary level.",
        "",
    ]
    return out


def _decomposition_section(results: Mapping[str, Any]) -> list[str]:
    d = results.get("conditions", {}).get("nominal", {}).get("decomposition")
    out = ["## Decomposition of V2L's Gap_B", ""]
    if not d:
        return out + ["Not recorded.", ""]
    rows = [
        ("Censoring: c(V2L, closed) minus c(VO, closed)", ival(d["censoring"]), "censoring"),
        ("Selection: Gap_B(VO)", ival(d["selection"]), "selection"),
        ("Total: Gap_B(V2L)", ival(d["total"]), "total"),
    ]
    out += table(["Term", "Estimate (interval)", "Part"], rows)
    out += [
        "Gap_B(V2L) = [c(V2L, closed) - c(VO, closed)] + Gap_B(VO), pooled, nominal condition, "
        "intervals at 0.05. The estimates add up to within "
        f"{sci(d.get('identity_error'))}.",
        "",
    ]
    return out


def _vp_section(results: Mapping[str, Any]) -> list[str]:
    nominal = results.get("conditions", {}).get("nominal", {})
    vp = nominal.get("methods", {}).get("VP")
    out = ["## VP: probe lives", ""]
    if not vp:
        return out + ["Not recorded.", ""]
    design = results.get("design", {})
    closed = nominal.get("cells", {}).get("VP", {}).get("closed", {}).get("policy", {})
    v2l = nominal.get("cells", {}).get("V2L", {}).get("closed", {}).get("policy", {})
    out += [
        f"Each life is a probe with probability {num(design.get('epsilon'), 2)}, drawn per order "
        "from the registered `probes` seed; a probe is not replaced and VP learns from probe "
        "lives only. Mean probe fraction over the orders: "
        f"{num(vp.get('probe_fraction'))}.",
        "",
    ]
    out += table(
        ["Arm", "Failed unreplaced (closed loop)", "Replacements per order"],
        [
            ("VP", num(closed.get("failed_fraction")), num(closed.get("replacements"), 1)),
            ("V2L", num(v2l.get("failed_fraction")), num(v2l.get("replacements"), 1)),
        ],
    )
    return out


def _step_section(results: Mapping[str, Any]) -> list[str]:
    nominal = results.get("conditions", {}).get("nominal", {})
    variants = nominal.get("gamma_variants", {})
    out = ["## Step size", ""]
    if not variants:
        return out + ["Not recorded.", ""]
    design = results.get("design", {})
    rows = []
    for g in design.get("gamma_variants", []):
        entry = variants.get(gamma_key(g), {})
        for arm, a in entry.items():
            parts = []
            for loop in LOOPS:
                got = [from_json_number(v) for v in a["final_alpha_t"].get(loop, [])]
                vals = [v for v in got if v is not None]
                if vals:
                    parts.append(f"{loop} {num(min(vals))} to {num(max(vals))}")
            rows.append(
                (
                    num(g, 3),
                    arm,
                    ival(a["gap_b"]["pooled"]),
                    ival(a["gap_b"]["stratum"]),
                    "; ".join(parts) or DASH,
                )
            )
    out += table(["gamma", "Arm", "Gap_B pooled", "Gap_B stratum", "Final alpha_t"], rows)
    out += [
        f"The primary rows use gamma {num(design.get('gamma'), 3)}. Nominal condition, intervals "
        "at 0.05.",
        "",
    ]
    return out


def _blocks_section(results: Mapping[str, Any]) -> list[str]:
    b = results.get("blocks")
    out = ["## Block sensitivity", ""]
    if not b:
        return out + ["Not recorded.", ""]
    out += [
        f"The evaluation units are split into {count(b.get('n_blocks'))} disjoint blocks by the "
        "registered `blocks` seed. Each block is its own fleet with a fresh learner, replayed in "
        "both loops over the same number of orders as the primary rows. The history per learner "
        "is a tenth as long, so this is a different quantity from the primary rows. The last "
        "rows give a Student-t interval over the block means.",
        "",
    ]
    arms = list(b["gap_b"])
    rows = []
    for i, blk in enumerate(b.get("blocks", []), start=1):
        rows.append((str(i), count(blk["n"]), *[num(blk["arms"][a]["gap"]) for a in arms]))
    for label, key in (("mean", "estimate"), ("low", "low"), ("high", "high")):
        rows.append((label, DASH, *[num(b["gap_b"][a].get(key)) for a in arms]))
    out += table(["Block", "Units", *[f"Gap_B {a}" for a in arms]], rows)
    return out


def _runs_section(results: Mapping[str, Any]) -> list[str]:
    runs = results.get("runs")
    if not runs:
        return []
    out = ["## Runs", ""]
    out += [
        f"This is full run {count(runs.get('number'))}. Its `results.json` is also kept as "
        f"`{runs.get('archive', DASH)}`, a copy that a later run does not replace.",
        "",
    ]
    earlier = runs.get("earlier", [])
    if not earlier:
        out += ["No earlier full run is recorded in the ledger.", ""]
    else:
        out += ["Earlier full runs, as the ledger records them:", ""]
        rows = []
        for e in earlier:
            labels = list(e.get("verdicts", {}).values())
            tally = ", ".join(
                f"{label} {labels.count(label)}" for label in ("win", "loss", "inconclusive")
            )
            rows.append(
                (
                    count(e.get("number")),
                    e.get("utc") or DASH,
                    _short(e.get("results_sha256")),
                    f"`{e['archive']}`" if e.get("archive") else DASH,
                    tally,
                )
            )
        out += table(
            ["Run", "Recorded (UTC)", "results.json sha256", "Archived copy", "Verdicts"], rows
        )
    failed = runs.get("failed_attempts", [])
    if failed:
        out += [
            "Earlier attempts that read the held-out units and did not finish (`full-failed` "
            "lines in the ledger), with the type of the error:",
            "",
        ]
        out += table(
            ["Attempt", "Recorded (UTC)", "Error type"],
            [
                (count(i), f.get("utc") or DASH, f"`{f.get('error_type', DASH)}`")
                for i, f in enumerate(failed, start=1)
            ],
        )
    return out


def _policy_section(results: Mapping[str, Any]) -> list[str]:
    out = ["## Policy outcomes (descriptive)", ""]
    rows = []
    for cond in CONDITIONS:
        cells = _cells_of(results, cond)
        for arm in ARMS:
            for loop in LOOPS:
                cell = cells.get(arm, {}).get(loop)
                if cell is None:
                    continue
                p = cell["policy"]
                rows.append(
                    (
                        cond,
                        arm,
                        loop,
                        num(p["failed_fraction"]),
                        num(p["replacements"], 1),
                        num(p["mean_rul_at_replacement"], 1),
                        num(p["mean_width"], 1),
                        f"{num(p['infinite_rows'], 1)} of {num(p['rows'], 1)}",
                    )
                )
    out += table(
        [
            "Condition",
            "Arm",
            "Loop",
            "Failed unreplaced",
            "Replacements",
            "Remaining life at replacement",
            "Mean finite width",
            "Rows with an infinite side",
        ],
        rows,
    )
    out += [
        "Per order: the fraction of units that failed unreplaced, the replacements, and the rows. "
        "Remaining life at replacement and widths are in cycles.",
        "",
    ]
    return out


def _alpha_section(results: Mapping[str, Any]) -> list[str]:
    out = ["## Quantiles and final alpha_t", ""]
    rows = []
    for cond in CONDITIONS:
        methods = results.get("conditions", {}).get(cond, {}).get("methods", {})
        for arm in ARMS:
            m = methods.get(arm)
            if m is None:
                continue
            if m.get("kind") == "split":
                q_lo, q_hi = m["quantiles"]
                rows.append((cond, arm, num(q_lo), num(q_hi), DASH))
                continue
            q_lo, q_hi = m["initial_quantiles"]
            parts = []
            for loop in LOOPS:
                got = [from_json_number(v) for v in m.get("final_alpha_t", {}).get(loop, [])]
                vals = [v for v in got if v is not None]
                if vals:
                    parts.append(f"{loop} {num(min(vals))} to {num(max(vals))}")
            rows.append((cond, f"{arm} (start)", num(q_lo), num(q_hi), "; ".join(parts) or DASH))
    out += table(["Condition", "Arm", "q_lo", "q_hi", "Final alpha_t over orders"], rows)
    out += [
        "Quantiles are in score units, r = (RUL - m) / s. The adaptive arms start from V1's "
        "calibration draw and move with every resolved life; the last column is the range of "
        "alpha_t at the end of the orders.",
        "",
    ]
    return out


def _values_section(results: Mapping[str, Any]) -> list[str]:
    tuned = results.get("tuned", {})
    design = results.get("design", {})
    out = ["## Values used", ""]
    out += [
        "Every value is v0.2's, read from `benchmarks/anchors.json`; v0.3 tunes nothing.",
        "",
    ]
    rows = [
        ("h (bound rule, cycles)", num(tuned.get("h"), 1)),
        ("M (decision stratum, cycles)", num(tuned.get("stratum_m"), 1)),
    ]
    for name, value in tuned.get("estimator", {}).items():
        rows.append(
            (f"estimator {name}", num(value, 4) if isinstance(value, float) else str(value))
        )
    out += table(["Value", "Used"], rows)
    shown = [
        ("k (engines at once)", count(design.get("k"))),
        ("R (orders)", count(design.get("r"))),
        ("alpha (two-sided)", num(design.get("alpha"))),
        ("gamma (ACI step)", num(design.get("gamma"))),
        ("ACI pool window", count(design.get("aci_window"))),
        ("cross-fitting folds", count(design.get("n_folds"))),
        ("probe probability epsilon", num(design.get("epsilon"), 2)),
        ("blocks", count(design.get("n_blocks"))),
    ]
    out += table(["Design constant", "Value"], shown)
    return out


def _limits(results: Mapping[str, Any]) -> list[str]:
    units = results.get("units", {})
    nominal = units.get("nominal", {}).get("eval", {})
    return [
        "Not field data. C-MAPSS trajectories come from NASA's C-MAPSS engine model; a positive or "
        "negative result here is about C-MAPSS degradation.",
        f"A second read. The {count(nominal.get('total'))} evaluation units were read once by "
        "v0.2. VO, VR and VP were not run on them before the freeze; V1, V2L and V3L were.",
        "VO needs the true label of rows a real plant would not see unless it inspects what it "
        "removes. It is an attribution device first.",
        "No physics feedback, one policy family at one threshold, one dataset family: v0.2's "
        "limits all carry over.",
        "The adaptive arms' per-unit values depend on the learner's state, which earlier units "
        "moved; the stated level of their intervals is nominal.",
    ]


# ----------------------------------------------------------------------------- documents


def _truth_lines(results: Mapping[str, Any]) -> list[str]:
    truth = results.get("truth")
    if not isinstance(truth, Mapping) or truth.get("capped_at") is None:
        return []
    cap = truth["capped_at"]
    return [
        f"Truth: min(remaining life, {cap} cycles). Bounds, scores, coverage and labels are "
        f"measured against it, and bounds are limited to {cap}. Remaining life at replacement "
        "(the cost) is uncapped.",
        "",
    ]


def render_results_md(results: Mapping[str, Any]) -> str:
    """The text of ``RESULTS.md`` (LF line ends, one final newline), from ``results`` alone."""
    out = ["# Results (SIMULATED data)", ""]
    out += _banner(results)
    out += [f"**{results.get('data', DATA_NOTE)}.**", ""]
    out += _truth_lines(results)
    out += [
        "Generated by `benchmarks/run.py` from `benchmarks/results.json`; every number here is "
        "read from `results.json`, and `python benchmarks/run.py --check` regenerates this file "
        "and compares it.",
        "",
    ]
    out += _run_lines(results)
    out += _runs_section(results)
    out += _verdict_section(results)
    out += _anchor_section(results)
    out += _units_section(results)
    out += _coverage_section(results)
    out += _gap_section(results)
    out += _decomposition_section(results)
    out += _vp_section(results)
    out += _step_section(results)
    out += _blocks_section(results)
    out += _policy_section(results)
    out += _alpha_section(results)
    out += _values_section(results)
    out += ["## What these results cannot say", ""]
    out += [f"- {x}" for x in _limits(results)]
    out.append("")
    return "\n".join(out).rstrip("\n") + "\n"


def render_readme_block(results: Mapping[str, Any]) -> str:
    """The README results block, markers included, LF line ends, no trailing newline."""
    out = [
        README_BEGIN,
        "",
        "<!-- Generated by benchmarks/run.py from benchmarks/results.json; "
        "do not edit between the markers. -->",
        "",
    ]
    if results.get("mode") == "quick":
        out += [f"> **{QUICK_BANNER}.** Development units only; nothing below is a result.", ""]
    out += [f"**{results.get('data', DATA_NOTE)}.**", ""]
    out += _truth_lines(results)
    rows = []
    for c in results.get("claims", []):
        if not c.get("primary"):
            continue
        main = _claim_interval(c)
        rows.append((c["claim"], c["row"], c.get("verdict") or DASH, ival(main), rule_of(main)))
    out += table(["Claim", "Row", "Verdict", "Estimate (interval)", "Interval rule"], rows)
    out += [
        _anchor_summary(results),
        "",
        f"Level {num(results.get('design', {}).get('primary_alpha'), 5)} for each primary row. "
        "Rules, secondary rows and every table: `benchmarks/RESULTS.md`.",
        "",
        README_END,
    ]
    return "\n".join(out)
