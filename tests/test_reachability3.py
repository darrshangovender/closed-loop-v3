"""scripts/reachability.py: can the five primary verdicts be reached at the registered sizes?"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
N_DEV = 60


@pytest.fixture(scope="module")
def reach() -> ModuleType:
    path = REPO / "scripts" / "reachability.py"
    spec = importlib.util.spec_from_file_location("closed_loop_v3_reachability", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def _small(reach: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """Few resamples and a short search keep every test quick; the logic is unchanged."""
    monkeypatch.setattr(reach, "RESAMPLES", 3)
    monkeypatch.setattr(reach, "MAX_SHIFT", 0.06)


def quick_doc(*, spread: float = 0.0, n: int = N_DEV, stratum_missing: int = 10) -> dict[str, Any]:
    """A ``--quick``-shaped document: per-unit lower-bound coverage of every arm and loop."""
    rng = np.random.default_rng(1)
    base = 0.97 + spread * rng.standard_normal(n)

    def cell(shift: float) -> dict[str, Any]:
        vals = np.clip(base + shift, 0.0, 1.0)
        stratum: list[float | None] = [float(v) for v in vals]
        for i in range(stratum_missing):
            stratum[i] = None  # a unit with no stratum checkpoint in some order
        return {"per_unit": {"cover_lo": [float(v) for v in vals], "stratum_cover_lo": stratum}}

    arms = {
        "VO": {"closed": cell(0.0), "open": cell(0.0)},
        "VR": {"closed": cell(0.0), "open": cell(0.0)},
        "V2L": {"closed": cell(-0.0), "open": cell(0.0)},
    }
    return {
        "mode": "quick",
        "hashes": {"code_sha256": "f" * 64},
        "conditions": {"nominal": {"eval_units": [f"FD001/{i}" for i in range(n)], "cells": arms}},
    }


# ----------------------------------------------------------------------------- the shifts


def test_lower_to_mean_only_lowers_and_reaches_the_target(reach: ModuleType) -> None:
    rng = np.random.default_rng(2)
    a = np.clip(0.9 + 0.05 * rng.standard_normal(50), 0, 1)
    b = np.clip(0.9 + 0.05 * rng.standard_normal(50), 0, 1)
    for target in (-0.08, -0.03, 0.0, 0.04):
        a2, b2 = reach.lower_to_mean(a, b, target)
        assert np.all(a2 <= a + 1e-15) and np.all(b2 <= b + 1e-15)  # never raised
        assert np.all(a2 >= 0) and np.all(b2 >= 0)
        assert float(np.mean(a2 - b2)) == pytest.approx(target, abs=1e-12)
    # a floor at 0 stops the mean short of the target, which the caller sees in the estimate
    c = np.full(10, 0.02)
    a2, _ = reach.lower_to_mean(c, c, -0.5)
    assert np.all(a2 == 0.0) and float(np.mean(a2 - c)) == pytest.approx(-0.02)
    assert not np.shares_memory(a, reach.lower_to_mean(a, b, 0.0)[0])  # inputs are copied


def test_concentrate_moves_only_the_carriers(reach: ModuleType) -> None:
    a = np.full(40, 0.95)
    b = np.full(40, 0.95)
    carriers = np.array([1, 5, 9, 33], dtype=np.intp)
    a2, b2 = reach.concentrate(a, b, -0.02, carriers)
    moved = np.flatnonzero(a2 != a)
    assert moved.tolist() == carriers.tolist() and np.array_equal(b2, b)
    assert float(np.mean(a2 - b2)) == pytest.approx(-0.02, abs=1e-12)
    a3, b3 = reach.concentrate(a, b, 0.02, carriers)  # a rise lowers the other side instead
    assert np.array_equal(a3, a) and np.flatnonzero(b3 != b).tolist() == carriers.tolist()
    assert np.all(a2 >= 0)


def test_carriers_are_a_tenth_of_the_units_without_repeats(reach: ModuleType) -> None:
    rng = np.random.default_rng(3)
    for n in (1, 9, 10, 11, 373):
        c = reach.carriers_for(n, rng)
        assert c.size == max(1, math.ceil(0.1 * n)) and len(set(c.tolist())) == c.size
        assert c.min() >= 0 and c.max() < n and np.all(np.diff(c) > 0)


def test_resample_is_with_replacement_to_the_registered_size(reach: ModuleType) -> None:
    a, b = np.arange(7, dtype=float), np.arange(7, dtype=float) * 2
    r1 = reach.resample((a, b), 373, np.random.default_rng(1))
    r2 = reach.resample((a, b), 373, np.random.default_rng(1))
    assert r1[0].size == 373 and np.array_equal(r1[0], r2[0])
    assert np.array_equal(r1[1], r1[0] * 2)  # pairs stay together


# ----------------------------------------------------------------------------- the rows


def test_the_five_primary_rows_at_the_registered_sizes(reach: ModuleType) -> None:
    rep = reach.reachability(quick_doc(spread=0.02))
    names = [r["row"] for r in rep["rows"]]
    assert names == [
        "C3-ORACLE Gap_B(VO), pooled",
        "C3-ORACLE Gap_B(VO), stratum",
        "C3-RTR Gap_B(VR), pooled",
        "C3-RTR Gap_B(VR), stratum",
        "C3-CAUSE c(VO, closed) - c(V2L, closed)",
    ]
    pooled = [r for r in rep["rows"] if r["row"].endswith("pooled")]
    assert all(r["n_target"] == 373 for r in pooled)
    stratum = [r for r in rep["rows"] if r["row"].endswith("stratum")]
    # the stratum rows take v0.2's smallest published count (309, 321, 321), not the dev share
    assert all(r["n_target"] == 309 for r in stratum)
    assert rep["stratum_size"]["n"] == 309
    assert rep["stratum_size"]["from_anchors"] == {
        "nominal/V1/gap_b/stratum_units": 309,
        "nominal/V2L/gap_b/stratum_units": 321,
        "nominal/V3L/gap_b/stratum_units": 321,
    }
    assert 309 != math.floor(373 * (N_DEV - 10) / N_DEV)  # the old rule gives a different size
    assert all(r["dev_units"] == N_DEV - 10 for r in stratum)  # units kept in both loops
    assert rep["stratum_size"]["dev_stratum_pairs"] == {r["row"]: N_DEV - 10 for r in stratum}
    cause = next(r for r in rep["rows"] if r["kind"] == "cause")
    assert cause["n_target"] == 373
    assert rep["primary_alpha"] == 0.05 / 5 and rep["quick_eval_units"] == N_DEV
    assert rep["input_code_sha256"] == "f" * 64
    for r in rep["rows"]:
        assert sum(r["labels_as_is"].values()) == reach.RESAMPLES
        assert r["guard_limit"] == r["n_target"] / 50


def anchors_doc(**counts: float) -> dict[str, Any]:
    ids = {f"nominal/{arm}/gap_b/stratum_units": v for arm, v in counts.items()}
    # other anchors must be ignored: the shifted condition's counts, closed-cell counts, other keys
    ids["shifted/V1/gap_b/stratum_units"] = 7.0
    ids["nominal/V1/closed/stratum_units"] = 5.0
    ids["nominal/V1/gap_b/stratum_cover"] = 3.0
    return {"anchors": [{"id": k, "value": v} for k, v in ids.items()]}


def test_the_stratum_size_is_the_smallest_published_nominal_count(reach: ModuleType) -> None:
    size = reach.stratum_size(anchors_doc(V1=250.0, V2L=180.0, V3L=400.0))
    assert size["n"] == 180  # the smallest, wherever it sits; not the first, last or largest
    assert size["from_anchors"] == {
        "nominal/V1/gap_b/stratum_units": 250,
        "nominal/V2L/gap_b/stratum_units": 180,
        "nominal/V3L/gap_b/stratum_units": 400,
    }
    rep = reach.reachability(quick_doc(spread=0.02), anchors=anchors_doc(V1=250.0, V2L=180.0))
    assert [r["n_target"] for r in rep["rows"]] == [373, 180, 373, 180, 373]


@pytest.mark.parametrize(
    "bad",
    [{"anchors": []}, {}, anchors_doc(V1=0.0), anchors_doc(V1=309.5), anchors_doc(V1=True)],
)
def test_a_missing_or_unusable_stratum_anchor_is_refused(
    reach: ModuleType, bad: dict[str, Any]
) -> None:
    with pytest.raises(ValueError):
        reach.stratum_size(bad)


def test_the_real_anchors_give_309(reach: ModuleType) -> None:
    anchors = json.loads((REPO / "benchmarks" / "anchors.json").read_text(encoding="utf-8"))
    assert reach.stratum_size(anchors)["n"] == 309


def test_the_markdown_says_the_stratum_size_is_known_only_after_the_run(
    reach: ModuleType,
) -> None:
    md = reach.render_md(reach.reachability(quick_doc(spread=0.02)))
    assert "309 units" in md and "known only after the run" in md
    assert "nominal/V1/gap_b/stratum_units = 309" in md
    assert "VO's and VR's own counts may differ" in md
    assert f"keeps only {N_DEV - 10} of its {N_DEV} units" in md


def test_a_row_with_no_gap_wins_and_a_large_one_loses(reach: ModuleType) -> None:
    rep = reach.reachability(quick_doc(spread=0.0))
    oracle = rep["rows"][0]
    assert oracle["labels_as_is"] == {"win": reach.RESAMPLES}  # a gap of exactly 0 is inside
    holds = oracle["uniform"]["at"]
    assert holds["0"]["labels"] == {"win": reach.RESAMPLES}
    assert holds["-0.08"]["labels"] == {"loss": reach.RESAMPLES}  # wholly below -band
    assert holds["-0.08"]["median_mean_reached"] == pytest.approx(-0.08, abs=1e-9)
    assert oracle["uniform"]["smallest_shift_all_loss"] is not None
    assert oracle["uniform"]["smallest_shift_all_loss"] < -0.03
    cause = rep["rows"][-1]
    at = cause["uniform"]["at"]
    assert at["0"]["labels"] == {"loss": reach.RESAMPLES}  # a difference of 0 is under the margin
    assert at["0.08"]["labels"] == {"win": reach.RESAMPLES}
    assert cause["uniform"]["smallest_shift_all_win"] is not None
    assert cause["uniform"]["smallest_shift_all_win"] > 0.03 - 1e-12


def test_the_search_stops_at_the_shift_limit(
    reach: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reach, "MAX_SHIFT", 0.01)  # one step of 0.01: not enough for a loss
    rep = reach.reachability(quick_doc(spread=0.0))
    assert rep["rows"][0]["uniform"]["smallest_shift_all_loss"] is None
    assert rep["rows"][0]["uniform"]["median_mean_reached_at_smallest"] is None


def test_the_result_is_reproducible_and_depends_on_the_seed(
    reach: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = quick_doc(spread=0.02)
    a = reach.reachability(doc)
    b = reach.reachability(doc)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    monkeypatch.setattr(reach, "SEED", reach.SEED + 1)
    c = reach.reachability(doc)
    assert json.dumps(c, sort_keys=True) != json.dumps(a, sort_keys=True)


# ----------------------------------------------------------------------------- the script


def test_main_writes_json_and_markdown_and_records_the_input_hash(
    reach: ModuleType, tmp_path: Path
) -> None:
    src = tmp_path / "quick.json"
    src.write_text(json.dumps(quick_doc(spread=0.02)), encoding="utf-8")
    out_json, out_md = tmp_path / "r.json", tmp_path / "docs" / "R.md"
    assert reach.main(["--input", str(src), "--json", str(out_json), "--md", str(out_md)]) == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    import hashlib

    assert rep["input_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert rep["source"] == "quick.json"  # a name, not a machine path
    md = out_md.read_text(encoding="utf-8")
    assert md.startswith("# Reachability of the primary verdicts")
    assert "dev units only" in md and "not results" in md
    assert "C3-CAUSE" in md and "C3-ORACLE" in md and "Smallest shift" in md
    assert "\r" not in md and not re.search(r"[A-Za-z]:[\\/]|/Users/", md)
    assert "0.010000" in md  # the primary level, 0.05 / 5


def test_main_refuses_an_input_that_is_not_a_quick_run(reach: ModuleType, tmp_path: Path) -> None:
    doc = quick_doc()
    doc["mode"] = "full"
    src = tmp_path / "results.json"
    src.write_text(json.dumps(doc), encoding="utf-8")
    code = reach.main(
        ["--input", str(src), "--json", str(tmp_path / "r.json"), "--md", str(tmp_path / "r.md")]
    )
    assert code == 1
    assert not (tmp_path / "r.json").exists() and not (tmp_path / "r.md").exists()


def test_main_refuses_anchors_with_no_stratum_count_and_writes_nothing(
    reach: ModuleType, tmp_path: Path
) -> None:
    src = tmp_path / "quick.json"
    src.write_text(json.dumps(quick_doc()), encoding="utf-8")
    anchors = tmp_path / "anchors.json"
    anchors.write_text(json.dumps({"anchors": []}), encoding="utf-8")
    argv = ["--input", str(src), "--json", str(tmp_path / "r.json"), "--md", str(tmp_path / "r.md")]
    assert reach.main([*argv, "--anchors", str(anchors)]) == 1
    assert not (tmp_path / "r.json").exists() and not (tmp_path / "r.md").exists()
    assert reach.main([*argv, "--anchors", str(tmp_path / "missing.json")]) == 1


def test_the_script_reads_no_held_out_unit_and_imports_no_data_loader() -> None:
    text = (REPO / "scripts" / "reachability.py").read_text(encoding="utf-8")
    imports = [ln for ln in text.splitlines() if re.match(r"\s*(from|import) ", ln)]
    joined = " ".join(imports)
    for forbidden in ("closed_loop_v2.data", "closed_loop_v3.gate", "HeldoutAccess", "audit"):
        assert forbidden not in joined, forbidden
    assert "development_units" not in text and "read_verified" not in text
