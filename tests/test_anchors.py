"""The anchors: v0.2's published numbers, their comparison, and the script that builds the file."""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from closed_loop.audit.prereg import file_sha256
from hypothesis import given, settings
from hypothesis import strategies as st

from closed_loop_v3 import anchors as A
from closed_loop_v3.verdicts import ANCHOR_TOL

REPO = Path(__file__).resolve().parents[1]
ANCHORS_JSON = REPO / "benchmarks" / "anchors.json"
V2 = REPO.parent / "closed-loop-v2"
needs_v2 = pytest.mark.skipif(
    not (V2 / "benchmarks" / "results.json").is_file(), reason="the v0.2 checkout is not beside"
)


def _results() -> dict[str, Any]:
    """A results document with a number at every anchor pointer."""
    doc: dict[str, Any] = {}
    for i, (_, pointer, reduce) in enumerate(A.anchor_specs()):
        node = doc
        parts = pointer[1:].split("/")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = [0.1 + i / 1000, 0.2 + i / 1000] if reduce else 0.5 + i / 1000
    return doc


def _doc_for(results: dict[str, Any]) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema": A.SCHEMA,
        "source": {k: "x" * 64 for k in A.SOURCE_KEYS},
        "tuned": {},
        "design": {},
        "anchors": [
            {"id": i, "pointer": p, "reduce": r, "value": A.anchor_value(results, p, r)}
            for i, p, r in A.anchor_specs()
        ],
    }
    doc["content_sha256"] = A.content_digest(doc)
    return doc


# ----------------------------------------------------------------------------- the specs


def test_there_are_seventy_registered_anchors_with_unique_ids() -> None:
    specs = A.anchor_specs()
    assert len(specs) == 70
    assert len({i for i, _, _ in specs}) == 70
    assert len({p for _, p, _ in specs}) == 62  # a list's min and max share one pointer
    per = {
        "pooled_c_lo": 12,
        "stratum_c_lo": 12,
        "stratum_units": 12 + 6,
        "gap_b/pooled": 6,
        "gap_b/stratum": 12,  # the six estimates and the six unit counts
        "final_alpha_t_min": 8,
        "final_alpha_t_max": 8,
    }
    for fragment, expected in per.items():
        assert sum(fragment in i for i, _, _ in specs) == expected, fragment
    assert {i.split("/")[1] for i, _, _ in specs} == {"V1", "V2L", "V3L"}
    assert {i.split("/")[0] for i, _, _ in specs} == {"nominal", "shifted"}
    reduced = [i for i, _, r in specs if r]
    assert all("V1" not in i for i in reduced)  # V1 has no alpha_t


def test_every_pointer_resolves_in_the_results_layout_the_pipeline_writes() -> None:
    results = _results()
    for anchor_id, pointer, reduce in A.anchor_specs():
        assert A.anchor_value(results, pointer, reduce) is not None, anchor_id


# ----------------------------------------------------------------------------- pointers, values


def test_resolve_pointer_follows_rfc_6901() -> None:
    doc = {"a": {"b/c": [10, {"d~e": 3}]}, "": 7}
    assert A.resolve_pointer(doc, "") == doc
    assert A.resolve_pointer(doc, "/a/b~1c/1/d~0e") == 3
    assert A.resolve_pointer(doc, "/a/b~1c/0") == 10
    for bad in ("a/b", "/a/zz", "/a/b~1c/9", "/a/b~1c/x", "/a/b~1c/0/q"):
        with pytest.raises(KeyError):
            A.resolve_pointer(doc, bad)


def test_anchor_value_reads_numbers_infinities_and_reduces_lists() -> None:
    doc = {"x": 0.25, "i": "inf", "n": "-inf", "t": True, "z": None, "s": "text", "l": [3, 1, 2]}
    assert A.anchor_value(doc, "/x", None) == 0.25
    assert A.anchor_value(doc, "/i", None) == math.inf
    assert A.anchor_value(doc, "/n", None) == -math.inf
    for key in ("t", "z", "s", "missing"):
        assert A.anchor_value(doc, f"/{key}", None) is None  # a bool is not a number here
    assert A.anchor_value(doc, "/l", "min") == 1 and A.anchor_value(doc, "/l", "max") == 3
    assert A.anchor_value({"l": []}, "/l", "min") is None
    assert A.anchor_value({"l": [1, "x"]}, "/l", "max") is None
    assert A.anchor_value(doc, "/x", "max") is None  # a reducer needs a list
    with pytest.raises(ValueError, match="unknown reducer"):
        A.anchor_value(doc, "/l", "mean")


# ----------------------------------------------------------------------------- the comparison


def test_compare_matches_identical_values_and_flags_none() -> None:
    results = _results()
    rows = A.compare(results, _doc_for(results))
    assert len(rows) == 70 and all(r.match and r.difference == 0.0 for r in rows)
    assert not A.has_mismatch(rows)


@settings(max_examples=60, deadline=None)
@given(delta=st.floats(min_value=-1e-6, max_value=1e-6, allow_nan=False))
def test_the_tolerance_is_one_in_a_billion(delta: float) -> None:
    results = _results()
    doc = _doc_for(results)
    doc["anchors"][0]["value"] = doc["anchors"][0]["value"] + delta
    row = A.compare(results, doc)[0]
    assert row.match == (abs(row.difference or 0.0) <= ANCHOR_TOL)
    if abs(delta) > 2 * ANCHOR_TOL:
        assert not row.match and A.has_mismatch(A.compare(results, doc))
    if abs(delta) < ANCHOR_TOL / 2:
        assert row.match


def test_one_anchor_out_of_tolerance_is_a_mismatch_whatever_the_rest_say() -> None:
    results = _results()
    doc = _doc_for(results)
    doc["anchors"][41]["value"] += 1e-8
    rows = A.compare(results, doc)
    assert [r.match for r in rows].count(False) == 1 and A.has_mismatch(rows)
    bad = next(r for r in rows if not r.match)
    assert bad.id == doc["anchors"][41]["id"] and bad.difference == pytest.approx(-1e-8)


def test_a_number_missing_from_the_results_is_a_mismatch_with_no_difference() -> None:
    results = _results()
    doc = _doc_for(results)
    del results["conditions"]["nominal"]["cells"]["V1"]["open"]["coverage_lo"]["estimate"]
    results["conditions"]["shifted"]["gap_b"]["V2L"]["pooled"]["estimate"] = None
    results["conditions"]["shifted"]["gap_b"]["V3L"]["pooled"]["estimate"] = "inf"  # not finite
    rows = A.compare(results, doc)
    wrong = [r for r in rows if not r.match]
    assert len(wrong) == 3 and all(r.v3_value is None and r.difference is None for r in wrong)
    assert A.has_mismatch(rows)


def test_no_rows_is_a_mismatch_and_dict_rows_work() -> None:
    assert A.has_mismatch([])
    assert not A.has_mismatch([{"match": True}, {"match": True}])
    assert A.has_mismatch([{"match": True}, {"match": False}])


def test_the_reducers_take_the_smallest_and_the_largest_alpha_t() -> None:
    results = _results()
    doc = _doc_for(results)
    mn = next(a for a in doc["anchors"] if a["id"].endswith("final_alpha_t_min"))
    mx = next(a for a in doc["anchors"] if a["id"].endswith("final_alpha_t_max"))
    assert mn["value"] < mx["value"]
    results_ptr = mn["pointer"][1:].split("/")
    node = results
    for p in results_ptr[:-1]:
        node = node[p]
    node[results_ptr[-1]] = [0.9, 0.1, 0.5]  # min 0.1 vs 0.1+i/1000: a different list, a mismatch
    rows = {r.id: r for r in A.compare(results, doc)}
    assert rows[mn["id"]].v3_value == 0.1 and not rows[mn["id"]].match
    assert rows[mx["id"]].v3_value == 0.9 and not rows[mx["id"]].match


# ----------------------------------------------------------------------------- the document


def test_the_digest_covers_everything_but_itself() -> None:
    doc = _doc_for(_results())
    assert A.content_digest(doc) == doc["content_sha256"]
    for edit in (
        lambda d: d["anchors"][3].update(value=0.123),
        lambda d: d["source"].update(prereg_sha256="y" * 64),
        lambda d: d["design"].update(k=5),
        lambda d: d["anchors"].pop(),
    ):
        edited = json.loads(json.dumps(doc))
        edit(edited)
        assert A.content_digest(edited) != doc["content_sha256"]
    assert A.content_digest({**doc, "content_sha256": "anything"}) == doc["content_sha256"]


def test_anchors_problems_finds_each_defect() -> None:
    results = _results()
    doc = _doc_for(results)
    manifest = doc["source"]["manifest_sha256"]
    assert A.anchors_problems(doc, manifest) == []

    def only(edit: Any, fragment: str, *, manifest_sha: str | None = manifest) -> None:
        edited = json.loads(json.dumps(doc))
        edit(edited)
        found = A.anchors_problems(edited, manifest_sha)
        assert any(fragment in p for p in found), (fragment, found)

    only(lambda d: d["anchors"][0].update(value=0.9), "edited")
    only(lambda d: None, "so its hash cannot be compared", manifest_sha=None)
    only(lambda d: None, "is not the hash of data/MANIFEST.json", manifest_sha="z" * 64)

    def drop(d: dict[str, Any]) -> None:
        d["anchors"].pop()
        d["content_sha256"] = A.content_digest(d)

    only(drop, "not the registered one")

    def repoint(d: dict[str, Any]) -> None:
        d["anchors"][0]["pointer"] = "/conditions/nominal/other"
        d["content_sha256"] = A.content_digest(d)

    only(repoint, "wrong pointer")

    def duplicate(d: dict[str, Any]) -> None:
        d["anchors"][1] = dict(d["anchors"][0])
        d["content_sha256"] = A.content_digest(d)

    only(duplicate, "repeated")

    def extra(d: dict[str, Any]) -> None:
        d["anchors"].append({"id": "extra", "pointer": "/x", "reduce": None, "value": 1.0})
        d["content_sha256"] = A.content_digest(d)

    only(extra, "unexpected")


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d.pop("source"),
        lambda d: d.update(schema="other/1"),
        lambda d: d["source"].pop("prereg_sha256"),
        lambda d: d.update(anchors=[]),
        lambda d: d["anchors"][0].update(value=None),
        lambda d: d["anchors"][0].update(value=math.inf),
        lambda d: d["anchors"][0].update(reduce="mean"),
        lambda d: d["anchors"].__setitem__(0, {"id": "a"}),
        lambda d: d.update(tuned=[]),
    ],
)
def test_a_malformed_document_is_refused(edit: Any, tmp_path: Path) -> None:
    doc = _doc_for(_results())
    edit(doc)
    path = tmp_path / "anchors.json"
    path.write_text(json.dumps(doc, allow_nan=True), encoding="utf-8")
    with pytest.raises(A.AnchorsError):
        A.load_anchors(path)
    assert A.anchors_problems(doc, "x" * 64)


def test_load_anchors_reports_unreadable_files(tmp_path: Path) -> None:
    with pytest.raises(A.AnchorsError, match="cannot read"):
        A.load_anchors(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(A.AnchorsError, match="not valid JSON"):
        A.load_anchors(bad)
    bad.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(A.AnchorsError, match="JSON object"):
        A.load_anchors(bad)


# ----------------------------------------------------------------------------- the real file


def test_the_checked_in_anchors_verify_against_the_checked_in_manifest() -> None:
    doc = A.load_anchors(ANCHORS_JSON)
    assert A.anchors_problems(doc, file_sha256(REPO / "data" / "MANIFEST.json")) == []
    assert len(doc["anchors"]) == 70
    assert doc["source"]["prereg_sha256"].startswith("b10b0ffd")
    assert doc["design"]["k"] == 20 and doc["design"]["r"] == 20
    assert doc["tuned"]["stratum_m"] == 35.0 and doc["tuned"]["h"] == 5.0


def test_the_checked_in_file_has_no_machine_path() -> None:
    text = ANCHORS_JSON.read_text(encoding="utf-8")
    assert "C:\\" not in text and "C:/" not in text and "/Users/" not in text


@needs_v2
def test_the_checked_in_anchors_are_v02s_published_numbers() -> None:
    """Every anchor's value is the number at its pointer in v0.2's own results.json."""
    doc = A.load_anchors(ANCHORS_JSON)
    v2_results = json.loads((V2 / "benchmarks" / "results.json").read_text(encoding="utf-8"))
    assert doc["source"]["results_sha256"] == file_sha256(V2 / "benchmarks" / "results.json")
    rows = A.compare(v2_results, doc)  # v0.2's results are the one place the anchors must match
    assert len(rows) == 70 and not A.has_mismatch(rows), [r.id for r in rows if not r.match]
    assert all(r.difference == 0.0 for r in rows)


# ----------------------------------------------------------------------------- make_anchors


def _make_module() -> ModuleType:
    path = REPO / "scripts" / "make_anchors.py"
    spec = importlib.util.spec_from_file_location("closed_loop_v3_make_anchors", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def make() -> ModuleType:
    return _make_module()


@needs_v2
def test_make_anchors_rebuilds_the_checked_in_file_byte_for_byte(make: ModuleType) -> None:
    doc = make.build_anchors(V2)
    assert (json.dumps(doc, indent=1) + "\n").encode("utf-8") == ANCHORS_JSON.read_bytes().replace(
        b"\r\n", b"\n"
    )


@pytest.fixture
def v2_copy(tmp_path: Path) -> Path:
    if not (V2 / "benchmarks" / "results.json").is_file():
        pytest.skip("the v0.2 checkout is not beside")
    root = tmp_path / "v2"
    (root / "benchmarks").mkdir(parents=True)
    for name in ("results.json", "ledger.jsonl", "tuned.json"):
        shutil.copy(V2 / "benchmarks" / name, root / "benchmarks" / name)
    return root


def test_make_anchors_refuses_files_that_disagree(make: ModuleType, v2_copy: Path) -> None:
    assert make.build_anchors(v2_copy)["anchors"]
    results = v2_copy / "benchmarks" / "results.json"
    original = results.read_bytes()
    results.write_bytes(original.replace(b'"mode"', b'"MODE"', 1))
    with pytest.raises(make.AnchorBuildError, match="results.json is not the file"):
        make.build_anchors(v2_copy)
    results.write_bytes(original)
    tuned = v2_copy / "benchmarks" / "tuned.json"
    tuned.write_bytes(tuned.read_bytes().replace(b'"h"', b'"H"', 1))
    with pytest.raises(make.AnchorBuildError, match="tuned.json is not the file"):
        make.build_anchors(v2_copy)
    shutil.copy(V2 / "benchmarks" / "tuned.json", tuned)
    ledger = v2_copy / "benchmarks" / "ledger.jsonl"
    ledger.write_bytes(ledger.read_bytes().replace(b'"kind"', b'"kinD"', 1))
    with pytest.raises(make.AnchorBuildError, match="ledger does not verify"):
        make.build_anchors(v2_copy)
    ledger.unlink()
    with pytest.raises(make.AnchorBuildError, match="does not exist"):
        make.build_anchors(v2_copy)


def test_make_anchors_main_reports_an_error_and_writes_nothing(
    make: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out" / "anchors.json"
    code = make.main(["--v2", str(tmp_path / "nowhere"), "--out", str(out)])
    assert code == 1 and "error" in capsys.readouterr().err
    assert not out.exists()


@needs_v2
def test_make_anchors_main_writes_the_file(
    make: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "anchors.json"
    assert make.main(["--v2", str(V2), "--out", str(out)]) == 0
    assert "70 anchors" in capsys.readouterr().out
    assert A.load_anchors(out)["content_sha256"] == A.load_anchors(ANCHORS_JSON)["content_sha256"]
