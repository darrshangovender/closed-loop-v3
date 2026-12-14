"""The generated documents: RESULTS.md and the README block are pure functions of results.json."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest
from _repo3 import README

from closed_loop_v3 import report
from closed_loop_v3.verdicts import ANCHOR_MISMATCH_NOTE

# built from pieces so that the packaging test does not match this file
MACHINE_PATH = r"[A-Za-z]:[\\/]|/" + "Users/|/" + "home/"

pytestmark = pytest.mark.slow  # the shared results come from one synthetic full run


@pytest.fixture
def results(synthetic_full: tuple[Path, dict[str, Any], str]) -> dict[str, Any]:
    return copy.deepcopy(synthetic_full[1])


def block_rows(block: str) -> list[list[str]]:
    rows = [line for line in block.splitlines() if line.startswith("| C3-")]
    return [[c.strip() for c in row.strip("|").split("|")] for row in rows]


# ----------------------------------------------------------------------------- the README block


def test_the_readme_block_has_the_markers_the_data_note_and_five_primary_rows(
    results: dict[str, Any],
) -> None:
    block = report.render_readme_block(results)
    assert block.startswith(report.README_BEGIN) and block.endswith(report.README_END)
    assert not block.endswith("\n")  # it is spliced between the markers
    assert "\r" not in block
    assert report.DATA_NOTE in block
    rows = block_rows(block)
    assert [r[0] for r in rows] == ["C3-ORACLE", "C3-ORACLE", "C3-CAUSE", "C3-RTR", "C3-RTR"]
    assert [r[1] for r in rows] == ["pooled", "stratum", "pooled", "pooled", "stratum"]
    assert "Level 0.01000 for each primary row" in block
    assert "QUICK RUN" not in block


def test_every_primary_cell_is_read_from_the_stored_claim(results: dict[str, Any]) -> None:
    block = report.render_readme_block(results)
    primary = [c for c in results["claims"] if c["primary"]]
    for c, cells in zip(primary, block_rows(block), strict=True):
        iv = c["intervals"].get("gap") or c["intervals"]["diff"]
        assert cells[2] == c["verdict"]
        assert cells[3] == f"{iv['estimate']:.4f} ({iv['low']:.4f} to {iv['high']:.4f})"
        assert cells[4] == iv["method"]


def test_an_anchor_mismatch_is_stated_in_the_block_and_the_report(results: dict[str, Any]) -> None:
    assert results["anchors"]["mismatch"] is True
    block = report.render_readme_block(results)
    assert "ANCHOR MISMATCH: 70 of 70 anchors" in block and "inconclusive by rule" in block
    md = report.render_results_md(results)
    assert ANCHOR_MISMATCH_NOTE in md


def test_matching_anchors_are_stated_as_such(results: dict[str, Any]) -> None:
    results["anchors"]["mismatch"] = False
    for r in results["anchors"]["rows"]:
        r["match"] = True
    block = report.render_readme_block(results)
    assert "Anchors: 70 of 70 match v0.2's published numbers within 1e-09." in block
    assert "ANCHOR MISMATCH" not in report.render_results_md(results)


def test_a_quick_result_wears_the_banner_everywhere(results: dict[str, Any]) -> None:
    results["mode"] = "quick"
    results["anchors"] = {"compared": False}
    for c in results["claims"]:
        c["anchor_mismatch"] = False
    for render in (report.render_readme_block, report.render_results_md):
        text = render(results)
        assert "QUICK RUN, NOT A RESULT" in text
        assert "Nothing below is a result" in text or "nothing below is a result" in text
    assert "Anchors: not compared in this mode." in report.render_readme_block(results)


# ----------------------------------------------------------------------------- RESULTS.md


def test_the_report_has_every_registered_section(results: dict[str, Any]) -> None:
    md = report.render_results_md(results)
    for heading in (
        "## Verdicts",
        "### Secondary rows",
        "## Anchors: v0.3 against v0.2's published numbers",
        "## Units",
        "## Lower-bound coverage by arm and loop",
        "## Gap_B: closed-loop minus open-loop c^lo, paired by unit",
        "## Decomposition of V2L's Gap_B",
        "## VP: probe lives",
        "## Step size",
        "## Block sensitivity",
        "## Runs",
        "## What these results cannot say",
    ):
        assert heading in md, heading
    for arm in ("V1", "V2L", "V3L", "VO", "VR", "VP"):
        assert f"| {arm} |" in md
    assert md.endswith("\n") and not md.endswith("\n\n") and "\r" not in md and "\t" not in md


def test_the_report_is_a_pure_function_of_results(results: dict[str, Any]) -> None:
    assert report.render_results_md(results) == report.render_results_md(copy.deepcopy(results))
    assert report.render_readme_block(results) == report.render_readme_block(copy.deepcopy(results))
    # a changed number changes the text, so --check's regeneration catches an edited results.json
    other = copy.deepcopy(results)
    other["claims"][0]["intervals"]["gap"]["estimate"] += 0.001
    assert report.render_results_md(other) != report.render_results_md(results)
    assert report.render_readme_block(other) != report.render_readme_block(results)


def test_the_text_has_no_absolutes_and_no_machine_path(results: dict[str, Any]) -> None:
    data = report.data_strings(results)
    for text in (report.render_results_md(results), report.render_readme_block(results)):
        assert report.absolutes_in(text, data) == []
        assert not re.search(MACHINE_PATH, text)
    assert report.absolutes_in("it is never wrong", []) == ["never"]
    assert report.absolutes_in("always, 100%", []) == ["always", "100%"]


def test_unit_counts_in_the_anchor_table_are_whole_numbers(results: dict[str, Any]) -> None:
    results["anchors"]["rows"] = [
        {
            "id": "nominal/V1/open/stratum_units",
            "pointer": "/p",
            "reduce": None,
            "v3_value": 372.0,
            "v2_value": 372.0,
            "difference": 0.0,
            "match": True,
        },
        {
            "id": "nominal/V1/open/pooled_c_lo",
            "pointer": "/q",
            "reduce": None,
            "v3_value": 0.96536601,
            "v2_value": 0.96536601,
            "difference": 0.0,
            "match": True,
        },
    ]
    md = report.render_results_md(results)
    assert "| nominal/V1/open/stratum_units | 372 | 372 |" in md
    assert "| nominal/V1/open/pooled_c_lo | 0.9654 | 0.9654 |" in md


def test_the_decomposition_identity_is_stated_and_the_numbers_add_up(
    results: dict[str, Any],
) -> None:
    d = results["conditions"]["nominal"]["decomposition"]
    assert (
        abs(d["censoring"]["estimate"] + d["selection"]["estimate"] - d["total"]["estimate"]) < 1e-9
    )
    assert d["identity_error"] < 1e-9
    assert "Selection: Gap_B(VO)" in report.render_results_md(results)


# ----------------------------------------------------------------------------- helpers


def test_small_helpers() -> None:
    assert report.gamma_key(0.005) == "0.005" and report.gamma_key(0.08) == "0.08"
    assert report.gamma_key(1) == "1.0"
    assert report.sci(1.234e-12) == "1.2e-12" and report.sci(None) == report.DASH
    assert report.sci("inf") == "inf"
    assert report.SCHEMA == "closed-loop-v3/results/1"


def test_the_readme_block_is_spliced_between_the_markers_and_only_there(
    results: dict[str, Any],
) -> None:
    block = report.render_readme_block(results)
    spliced = report.splice_readme(README, block)
    assert spliced.startswith("# Test\n\nIntro.\n\n") and spliced.endswith("\n\nEnd.\n")
    assert "nothing yet" not in spliced and report.readme_block_of(spliced) == block
    assert report.splice_readme(spliced, block) == spliced  # idempotent
    for broken in (
        README.replace(report.README_END, ""),
        README.replace(report.README_BEGIN, ""),
        README + report.README_BEGIN + "\n" + report.README_END + "\n",  # twice
        README.replace(report.README_BEGIN, "X").replace(report.README_END, report.README_BEGIN),
    ):
        with pytest.raises(report.MarkerError):
            report.splice_readme(broken, block)


def test_json_is_written_with_infinities_as_strings_and_read_back(results: dict[str, Any]) -> None:
    text = report.to_json({"a": float("inf"), "b": float("-inf"), "c": float("nan"), "d": 1.5})
    parsed = json.loads(text)
    assert parsed["a"] == "inf" and parsed["b"] == "-inf" and parsed["c"] is None
    assert report.from_json_number("inf") == float("inf") and report.from_json_number(None) is None
    again = report.to_json(json.loads(report.to_json(results)))
    assert again == report.to_json(results)  # a fixed point: results.json is its own render
