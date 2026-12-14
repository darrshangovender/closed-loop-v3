"""``benchmarks/run.py`` on a temporary root: freeze, full run, check and quick run.

Every test runs against a miniature repository under ``tmp_path`` (``tests/_repo3.py``): its own
pre-registration with the registered-values table, an ``anchors.json`` of made-up values, a
manifest, a ledger and a README. Tests that need data use synthetic C-MAPSS files for all four
subsets, swapped in as the manifest in use, so ``HeldoutAccess3`` treats the files as synthetic and
accepts the temporary ledger. Nothing here reads the real data: an autouse fixture points
``CLOSED_LOOP_V2_DATA`` at an empty folder unless a test asks for the synthetic files, and another
fails the test if the real repository's ledger, results or README change.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from _repo3 import (
    PREREG,
    invoke,
    kinds,
    load_run_module,
    mini_repo,
    small_design,
    synthetic_dataset,
    write_anchors,
)
from closed_loop.audit.ledger import Ledger
from closed_loop.audit.prereg import file_sha256
from closed_loop_v2.data import load, paths
from synthetic_cmapss import Synthetic, heldout_names, recording_opens

from closed_loop_v3 import anchors as anchors_mod
from closed_loop_v3 import report

REPO = Path(__file__).resolve().parents[1]
WATCHED = (
    "benchmarks/ledger.jsonl",
    "benchmarks/results.json",
    "benchmarks/RESULTS.md",
    "README.md",
)


@pytest.fixture(scope="module")
def run_module() -> ModuleType:
    return load_run_module()


def _snapshot() -> dict[str, bytes | None]:
    return {n: (REPO / n).read_bytes() if (REPO / n).exists() else None for n in WATCHED}


@pytest.fixture(autouse=True)
def _the_real_repository_is_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_module: ModuleType
) -> Iterator[None]:
    """No real data, no shared lock, a small design; and the real records must not change."""
    empty = tmp_path / "no-data-here"
    empty.mkdir()
    monkeypatch.setenv(paths.DATA_ENV, str(empty))
    monkeypatch.delenv("CLOSED_LOOP_V3_LOCK", raising=False)
    monkeypatch.setattr(run_module, "DESIGN", small_design(run_module))
    before = _snapshot()
    load.clear_cache()
    yield
    load.clear_cache()
    assert _snapshot() == before, "a test changed the real repository's ledger, results or README"


@pytest.fixture
def repo(tmp_path: Path, run_module: ModuleType) -> Path:
    return mini_repo(tmp_path / "repo", run_module)


@pytest.fixture
def dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Synthetic:
    return synthetic_dataset(tmp_path, monkeypatch)


def prereg_text(repo: Path) -> str:
    return (repo / "docs" / "PREREGISTRATION.md").read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- freeze


def test_freeze_records_the_four_hashes_and_refuses_twice(
    run_module: ModuleType, repo: Path
) -> None:
    code, text = invoke(run_module, repo, "--freeze")
    assert code == 0, text
    (entry,) = Ledger(repo / "benchmarks" / "ledger.jsonl").entries()
    assert entry["kind"] == "freeze"
    hashes = run_module.hashes_now(run_module.Paths(repo))
    assert set(hashes) == {"prereg_sha256", "code_sha256", "anchors_sha256", "manifest_sha256"}
    assert all(entry[k] == v for k, v in hashes.items())
    assert entry["manifest_sha256"] == file_sha256(repo / "data" / "MANIFEST.json")
    assert entry["anchors_sha256"] == file_sha256(repo / "benchmarks" / "anchors.json")
    assert (
        entry["v2_prereg_sha256"]
        == json.loads((repo / "benchmarks" / "anchors.json").read_text(encoding="utf-8"))["source"][
            "prereg_sha256"
        ]
    )
    assert entry["seed_labels"] == {
        "v2": ["fit-nominal", "fit-shifted", "calib-draw", "orders"],
        "v3": ["probes", "interval-order", "blocks"],
    }
    assert entry["design"]["stratum_m"] == 100.0  # the tuned M, from anchors.json
    code, text = invoke(run_module, repo, "--freeze")
    assert code == 1 and "refusing to freeze" in text
    assert kinds(repo) == ["freeze"]


@pytest.mark.parametrize(
    "broken",
    [
        "no prereg",
        "no anchors",
        "no manifest",
        "edited anchors",
        "bad manifest hash",
        "dropped anchor",
        "design differs",
    ],
)
def test_freeze_refuses_without_its_files(run_module: ModuleType, repo: Path, broken: str) -> None:
    anchors = repo / "benchmarks" / "anchors.json"
    doc = json.loads(anchors.read_text(encoding="utf-8"))
    if broken == "no prereg":
        (repo / "docs" / "PREREGISTRATION.md").unlink()
    elif broken == "no anchors":
        anchors.unlink()
    elif broken == "no manifest":
        (repo / "data" / "MANIFEST.json").unlink()
    elif broken == "edited anchors":
        doc["anchors"][0]["value"] = 0.123  # the content digest no longer matches
        write_anchors(repo, doc)
    elif broken == "bad manifest hash":
        (repo / "data" / "MANIFEST.json").write_text('{"files": {"a": "b"}}', encoding="utf-8")
    elif broken == "dropped anchor":
        doc["anchors"] = doc["anchors"][1:]
        doc["content_sha256"] = anchors_mod.content_digest(doc)
        write_anchors(repo, doc)
    else:
        doc["design"]["k"] = 99
        doc["content_sha256"] = anchors_mod.content_digest(doc)
        write_anchors(repo, doc)
    code, text = invoke(run_module, repo, "--freeze")
    assert code == 1 and "refusing to freeze" in text, text
    assert not (repo / "benchmarks" / "ledger.jsonl").exists()


@pytest.mark.parametrize("marker", ["[T]", "[R]", "DRAFT", "Placeholders:"])
def test_freeze_refuses_a_placeholder(run_module: ModuleType, repo: Path, marker: str) -> None:
    path = repo / "docs" / "PREREGISTRATION.md"
    path.write_bytes((prereg_text(repo) + f"\nSomething = {marker}\n").encode())
    code, text = invoke(run_module, repo, "--freeze")
    assert code == 1 and f"still contains {marker!r}" in text, text
    assert not (repo / "benchmarks" / "ledger.jsonl").exists()


def test_freeze_refuses_without_the_registered_table_and_prints_it(
    run_module: ModuleType, repo: Path
) -> None:
    path = repo / "docs" / "PREREGISTRATION.md"
    _, table = invoke(run_module, repo, "--registered-table")
    path.write_bytes(PREREG.encode())
    code, text = invoke(run_module, repo, "--freeze")
    assert code == 1 and "registered-values table" in text
    assert table.strip("\n") in text  # printed, ready to paste
    assert not (repo / "benchmarks" / "ledger.jsonl").exists()
    edited = table.replace("| `k` | 4 |", "| `k` | 5 |")
    assert edited != table
    path.write_bytes((PREREG + "\n" + edited).encode())  # a number that differs from the code
    code, text = invoke(run_module, repo, "--freeze")
    assert code == 1 and "registered-values table" in text
    assert not (repo / "benchmarks" / "ledger.jsonl").exists()


def test_freeze_accepts_the_table_with_crlf_line_ends(run_module: ModuleType, repo: Path) -> None:
    path = repo / "docs" / "PREREGISTRATION.md"
    path.write_bytes(prereg_text(repo).replace("\n", "\r\n").encode())
    code, text = invoke(run_module, repo, "--freeze")
    assert code == 0, text
    assert kinds(repo) == ["freeze"]


def test_the_registered_table_prints_every_value_exactly(
    run_module: ModuleType, repo: Path
) -> None:
    code, text = invoke(run_module, repo, "--registered-table")
    assert code == 0
    assert f"| `PRIMARY_ALPHA` | {0.05 / 5!r} |" in text  # every digit, not rounded
    assert "| `N_PRIMARY` | 5 |" in text
    assert "| `BAND` | 0.03 |" in text and "| `CAUSE_MARGIN` | 0.03 |" in text
    assert "| `ANCHOR_TOL` | 1e-09 |" in text
    assert "| `stratum_m` | 100.0 | `benchmarks/anchors.json` |" in text  # from anchors.json
    assert "| `k` | 4 |" in text  # the design in use
    assert "| `gamma_variant.0` | 0.005 |" in text and "| `gamma_variant.1` | 0.08 |" in text
    assert "| `BET_TRUNCATION` | 0.75 |" in text
    assert "| `SPREAD_KURTOSIS_DIVISOR` | 50.0 |" in text
    assert "| `estimator.learning_rate` | 0.2 | `benchmarks/anchors.json` |" in text
    assert "| `v2_prereg_sha256` | `" + "b" * 64 + "` |" in text
    assert not (repo / "benchmarks" / "ledger.jsonl").exists()  # reads no ledger


# ----------------------------------------------------------------------------- full: refusals


def test_full_refuses_without_a_freeze(run_module: ModuleType, repo: Path) -> None:
    code, text = invoke(run_module, repo, "--full")
    assert code == 1 and "no freeze entry" in text
    assert not (repo / "benchmarks" / "ledger.jsonl").exists()


@pytest.mark.parametrize("what", ["prereg", "anchors", "manifest", "code"])
def test_full_refuses_on_changed_bytes(run_module: ModuleType, repo: Path, what: str) -> None:
    assert invoke(run_module, repo, "--freeze")[0] == 0
    if what == "prereg":
        (repo / "docs" / "PREREGISTRATION.md").write_bytes(
            PREREG.replace("C3-RTR", "C3-X").encode()
        )
    elif what == "anchors":
        doc = json.loads((repo / "benchmarks" / "anchors.json").read_text(encoding="utf-8"))
        doc["anchors"][0]["value"] = 0.25
        doc["content_sha256"] = anchors_mod.content_digest(doc)
        write_anchors(repo, doc)
    elif what == "manifest":
        (repo / "data" / "MANIFEST.json").write_text('{"files": {"x": "y"}}', encoding="utf-8")
    else:  # v0.2 let a changed code hash through with a warning; v0.3 refuses
        (repo / "closed_loop_v3" / "mod.py").write_text("x = 2\n", encoding="utf-8")
    code, text = invoke(run_module, repo, "--full")
    assert code == 1 and "differs from the freeze entry" in text, text
    assert kinds(repo) == ["freeze"]  # no held-out read, no run entry


def test_full_refuses_at_high_commit_charge(run_module: ModuleType, repo: Path) -> None:
    assert invoke(run_module, repo, "--freeze")[0] == 0
    code, text = invoke(run_module, repo, "--full", reader=lambda: 95.0)
    assert code == 3 and "refused" in text
    assert kinds(repo) == ["freeze"]


def test_a_held_lock_refuses(run_module: ModuleType, repo: Path, tmp_path: Path) -> None:
    lock = tmp_path / "heavy.lock"
    lock.write_text("owner=someone else\n", encoding="utf-8")
    code, text = invoke(run_module, repo, "--quick", "--lock", str(lock))
    assert code == 3 and "held" in text
    assert lock.read_text(encoding="utf-8") == "owner=someone else\n"  # left alone


def test_full_refuses_when_the_registered_table_is_missing_after_the_freeze(
    run_module: ModuleType, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert invoke(run_module, repo, "--freeze")[0] == 0
    # a registered value in the code changes after the freeze (as if verdicts.py were edited)
    monkeypatch.setattr(run_module, "BAND", 0.05)
    code, text = invoke(run_module, repo, "--full")
    assert code == 1 and "registered-values table" in text, text
    assert kinds(repo) == ["freeze"]
    code, text = invoke(run_module, repo, "--check")
    assert code == 1 and "registered values: DIFFER" in text, text


def test_full_without_data_is_not_run_and_writes_no_ledger_line(
    run_module: ModuleType, repo: Path
) -> None:
    assert invoke(run_module, repo, "--freeze")[0] == 0
    code, text = invoke(run_module, repo, "--full")
    assert code == 4 and "not run" in text, text
    assert kinds(repo) == ["freeze"]


def test_full_with_broken_readme_markers_is_not_run(
    run_module: ModuleType, repo: Path, dataset: Synthetic
) -> None:
    assert invoke(run_module, repo, "--freeze")[0] == 0
    readme = repo / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8").replace(report.README_END, ""), "utf-8")
    code, text = invoke(run_module, repo, "--full")
    assert code == 4 and "README results block cannot be written" in text, text
    assert kinds(repo) == ["freeze"]


def test_check_on_an_unfrozen_repository(run_module: ModuleType, repo: Path) -> None:
    code, text = invoke(run_module, repo, "--check")
    assert code == 0 and "NOT FROZEN" in text and "results: none published yet" in text, text


def test_check_finds_a_broken_ledger(run_module: ModuleType, repo: Path) -> None:
    assert invoke(run_module, repo, "--freeze")[0] == 0
    ledger = repo / "benchmarks" / "ledger.jsonl"
    ledger.write_text(ledger.read_text("utf-8").replace('"kind"', '"kinD"'), "utf-8")
    code, text = invoke(run_module, repo, "--check")
    assert code == 1 and "BROKEN" in text, text


def test_check_reports_a_wrong_expected_head(run_module: ModuleType, repo: Path) -> None:
    assert invoke(run_module, repo, "--freeze")[0] == 0
    code, text = invoke(run_module, repo, "--check", "--head", "0" * 64)
    assert code == 1 and "BROKEN" in text, text


def test_check_fails_on_an_edited_anchor_or_prereg(run_module: ModuleType, repo: Path) -> None:
    assert invoke(run_module, repo, "--freeze")[0] == 0
    assert invoke(run_module, repo, "--check")[0] == 0
    prereg = repo / "docs" / "PREREGISTRATION.md"
    original = prereg.read_bytes()
    prereg.write_bytes(original + b"more\n")
    code, text = invoke(run_module, repo, "--check")
    assert code == 1 and "prereg: CHANGED" in text, text
    prereg.write_bytes(original)
    anchors = repo / "benchmarks" / "anchors.json"
    doc = json.loads(anchors.read_text(encoding="utf-8"))
    doc["anchors"][0]["value"] = 0.9
    write_anchors(repo, doc)  # the digest is now wrong, and the file hash differs from the freeze
    code, text = invoke(run_module, repo, "--check")
    assert code == 1 and "anchors" in text, text


def test_usage_errors_exit_2(run_module: ModuleType, repo: Path) -> None:
    with pytest.raises(SystemExit) as info:
        run_module.main(["--root", str(repo), "--quick", "--check"])
    assert info.value.code == 2


# ----------------------------------------------------------------------------- full and check


def _full(run_module: ModuleType, repo: Path) -> tuple[dict[str, Any], str]:
    assert invoke(run_module, repo, "--freeze")[0] == 0
    code, text = invoke(run_module, repo, "--full")
    assert code == 0, text
    return json.loads((repo / "benchmarks" / "results.json").read_text(encoding="utf-8")), text


@pytest.fixture
def full_state(
    synthetic_full: tuple[Path, dict[str, Any], str],
) -> tuple[Path, dict[str, Any], str]:
    """One synthetic full run (made-up anchors, so a mismatch), shared by the tests that read it.

    Its repository is copied per test, so a test may edit the files it checks.
    """
    return synthetic_full


def test_the_full_run_writes_the_ledger_lines_and_the_documents(
    full_state: tuple[Path, dict[str, Any], str],
) -> None:
    repo, results, _ = full_state
    entries = Ledger(repo / "benchmarks" / "ledger.jsonl").entries()
    assert [e["kind"] for e in entries] == ["freeze", "heldout-use", "full"]
    use = entries[1]
    assert use["what"] == "eval" and use["n"] == 1
    assert all(use[k] == entries[0][k] for k in ("prereg_sha256", "code_sha256", "anchors_sha256"))
    assert entries[-1]["results_sha256"] == file_sha256(repo / "benchmarks" / "results.json")
    assert results["mode"] == "full"
    assert results["tuned"]["source"] == "anchors.json"
    assert results["hashes"]["prereg_sha256"] == entries[0]["prereg_sha256"]
    assert results["runs"] == {
        "number": 1,
        "archive": "benchmarks/runs/results-run-1.json",
        "earlier": [],
        "failed_attempts": [],
    }
    archived = repo / "benchmarks" / "runs" / "results-run-1.json"
    assert archived.read_bytes() == (repo / "benchmarks" / "results.json").read_bytes()
    readme = (repo / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("# Test\n\nIntro.\n\n") and readme.endswith("\n\nEnd.\n")
    assert report.DATA_NOTE in readme and "nothing yet" not in readme
    assert (repo / "benchmarks" / "RESULTS.md").is_file()


def test_the_full_run_has_the_registered_rows_and_arms(
    full_state: tuple[Path, dict[str, Any], str],
) -> None:
    _, results, _ = full_state
    primary = [(c["claim"], c["row"]) for c in results["claims"] if c["primary"]]
    assert [c for c, _ in primary] == ["C3-ORACLE", "C3-ORACLE", "C3-CAUSE", "C3-RTR", "C3-RTR"]
    nominal = results["conditions"]["nominal"]
    assert set(nominal["cells"]) == {"V1", "V2L", "V3L", "VO", "VR", "VP"}
    assert set(nominal["gamma_variants"]) == {"0.005", "0.08"}
    assert results["design"]["primary_alpha"] == 0.05 / 5
    assert results["open_loop_check"]["nominal"]["equal"] is True
    assert results["blocks"]["n_blocks"] == 3


def test_made_up_anchors_make_every_primary_row_inconclusive(
    full_state: tuple[Path, dict[str, Any], str],
) -> None:
    """The anchors here are not v0.2's, so the rule applies whatever the intervals say."""
    _, results, text = full_state
    assert results["anchors"]["compared"] is True and results["anchors"]["mismatch"] is True
    primary = [c for c in results["claims"] if c["primary"]]
    assert len(primary) == 5
    assert all(c["verdict"] == "inconclusive" and c["anchor_mismatch"] is True for c in primary)
    assert any(not r["match"] for r in results["anchors"]["rows"])


@pytest.fixture
def full_copy(
    full_state: tuple[Path, dict[str, Any], str], tmp_path: Path, run_module: ModuleType
) -> Iterator[Path]:
    """The state of ``full_state`` copied to a fresh root (the tests edit it)."""
    import shutil

    repo, _, _ = full_state
    root = tmp_path / "copy"
    shutil.copytree(repo, root)
    yield root


def _edited(run_module: ModuleType, repo: Path, path: Path, change: Any, expect: str) -> None:
    original = path.read_bytes()
    path.write_bytes(change(original))
    try:
        code, text = invoke(run_module, repo, "--check")
        assert code == 1 and expect in text, text
    finally:
        path.write_bytes(original)


def test_check_passes_on_the_untouched_full_run(run_module: ModuleType, full_copy: Path) -> None:
    code, text = invoke(run_module, full_copy, "--check")
    assert code == 0 and "results: OK" in text and "registered values: MATCH" in text, text


def test_check_catches_every_edit_of_the_published_files(
    run_module: ModuleType, full_copy: Path, full_state: tuple[Path, dict[str, Any], str]
) -> None:
    repo = full_copy
    _, results, _ = full_state
    md = repo / "benchmarks" / "RESULTS.md"
    results_json = repo / "benchmarks" / "results.json"
    _edited(run_module, repo, md, lambda b: b.replace(b"inconclusive", b"win", 1), "RESULTS.md is")
    _edited(run_module, repo, md, lambda b: b + b"extra\n", "RESULTS.md is not what")
    _edited(
        run_module,
        repo,
        repo / "README.md",
        lambda b: b.replace(b"| C3-RTR |", b"| C3-RTR  |", 1),
        "README",
    )
    _edited(
        run_module,
        repo,
        results_json,
        lambda b: b.replace(b'"verdict": "inconclusive"', b'"verdict": "win"', 1),
        "differs from the digest",
    )
    # the archived copy is checked against the digest the ledger recorded
    archived = repo / "benchmarks" / "runs" / "results-run-1.json"
    _edited(
        run_module, repo, archived, lambda b: b.replace(b'"mode"', b'"MODE"', 1), "archived copy"
    )
    _edited(
        run_module,
        repo,
        repo / "docs" / "PREREGISTRATION.md",
        lambda b: b + b"more\n",
        "prereg: CHANGED",
    )
    assert invoke(run_module, repo, "--check")[0] == 0  # every file restored


def test_check_rebuilds_the_labels_and_the_anchor_flags(
    run_module: ModuleType, full_copy: Path
) -> None:
    """Edits that keep results.json's digest right (the ledger is re-sealed by the test) are still
    caught by the rules: a label that is not what its interval gives, an interval moved across a
    band edge, an anchor row's match flag, the mismatch flag."""
    repo = full_copy
    path = repo / "benchmarks" / "results.json"
    original = path.read_bytes()

    def reseal(edited: dict[str, Any]) -> None:
        """Write ``edited`` as results.json, and make the ledger's last entry, the archive and the
        documents agree with it, so that only the rules can object."""
        text = report.to_json(edited)
        path.write_text(text, encoding="utf-8", newline="\n")
        (repo / "benchmarks" / "runs" / "results-run-1.json").write_text(
            text, encoding="utf-8", newline="\n"
        )
        _, md, block = run_module.render_documents(text)
        (repo / "benchmarks" / "RESULTS.md").write_text(md, encoding="utf-8", newline="\n")
        readme = (repo / "README.md").read_text(encoding="utf-8")
        (repo / "README.md").write_text(
            report.splice_readme(readme, block), encoding="utf-8", newline="\n"
        )
        entries = Ledger(repo / "benchmarks" / "ledger.jsonl").entries()
        digest = file_sha256(path)
        rewritten = [dict(e) for e in entries]
        rewritten[-1]["results_sha256"] = digest
        _rewrite_ledger(repo / "benchmarks" / "ledger.jsonl", rewritten)

    def check() -> tuple[int, str]:
        return invoke(run_module, repo, "--check")

    # 1. a primary label is not what its interval gives (made-up anchors: all are inconclusive, so
    #    the rule with a flag cleared would give another label only when the flag is cleared)
    edited = json.loads(original.decode("utf-8"))
    edited["claims"][0]["verdict"] = "win"
    reseal(edited)
    code, text = check()
    assert code == 1 and "stored label" in text, text
    # 2. the mismatch flag is cleared on every row but the anchor table still has a mismatch
    edited = json.loads(original.decode("utf-8"))
    edited["anchors"]["mismatch"] = False
    reseal(edited)
    code, text = check()
    assert code == 1 and "mismatch flag" in text, text
    # 3. one anchor row says it matched
    edited = json.loads(original.decode("utf-8"))
    row = next(r for r in edited["anchors"]["rows"] if not r["match"])
    row["match"] = True
    reseal(edited)
    code, text = check()
    assert code == 1 and "stored anchor rows" in text, text
    # 4. a claim's own anchor flag
    edited = json.loads(original.decode("utf-8"))
    edited["claims"][0]["anchor_mismatch"] = False
    reseal(edited)
    code, text = check()
    assert code == 1 and "anchor flag" in text, text


@pytest.mark.parametrize("claim", ["C3-ORACLE", "C3-CAUSE", "C3-RTR"])
def test_check_rebuilds_the_label_of_every_primary_claim(
    run_module: ModuleType, full_copy: Path, claim: str
) -> None:
    """A wrong stored label is caught on each primary claim, not only the first."""
    repo = full_copy
    results = json.loads((repo / "benchmarks" / "results.json").read_text(encoding="utf-8"))
    rows = [c for c in results["claims"] if c["primary"] and c["claim"] == claim]
    assert rows
    for target in rows:
        target["verdict"] = "win" if target["verdict"] != "win" else "loss"
    _publish(run_module, repo, results)
    code, text = invoke(run_module, repo, "--check")
    assert code == 1 and "stored label" in text, text
    assert all(f"{claim} {c['row']}" in text for c in rows), text


def test_check_fails_when_the_readme_lost_its_result_markers(
    run_module: ModuleType, full_copy: Path
) -> None:
    readme = full_copy / "README.md"
    text = readme.read_text(encoding="utf-8")
    assert report.README_BEGIN in text and report.README_END in text
    readme.write_text(text.replace(report.README_BEGIN, "").replace(report.README_END, ""))
    code, out = invoke(run_module, full_copy, "--check")
    assert code == 1 and "no results block markers" in out, out


def test_check_fails_on_a_held_out_read_with_no_outcome_line(
    run_module: ModuleType, repo: Path
) -> None:
    """A ``heldout-use`` line that no ``full`` or ``full-failed`` line follows: the run died
    between the read and its record."""
    assert invoke(run_module, repo, "--freeze")[0] == 0
    Ledger(repo / "benchmarks" / "ledger.jsonl").append("heldout-use", n=1, what="eval")
    code, text = invoke(run_module, repo, "--check")
    assert code == 1 and "no full or full-failed line" in text, text
    assert run_module.orphan_reads([{"kind": "heldout-use"}, {"kind": "full"}]) == 0
    assert run_module.orphan_reads([{"kind": "heldout-use"}, {"kind": "full-failed"}]) == 0
    assert run_module.orphan_reads([{"kind": "heldout-use"}, {"kind": "heldout-use"}]) == 2
    assert run_module.orphan_reads([{"kind": "freeze"}, {"kind": "heldout-use"}]) == 1


def test_a_failed_attempt_that_read_the_data_is_listed_in_the_next_run(
    run_module: ModuleType, repo: Path, dataset: Synthetic, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert invoke(run_module, repo, "--freeze")[0] == 0
    real = run_module.evaluate_condition

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("something broke in /some/path")

    monkeypatch.setattr(run_module, "evaluate_condition", boom)
    with pytest.raises(RuntimeError):
        invoke(run_module, repo, "--full")
    code, text = invoke(run_module, repo, "--check")
    assert code == 0 and "failed after a held-out read or paused: 1" in text, text
    monkeypatch.setattr(run_module, "evaluate_condition", real)
    code, text = invoke(run_module, repo, "--full")
    assert code == 0, text
    results = json.loads((repo / "benchmarks" / "results.json").read_text(encoding="utf-8"))
    (attempt,) = results["runs"]["failed_attempts"]
    assert attempt["error_type"] == "RuntimeError" and attempt["utc"]
    assert "/some/path" not in json.dumps(results["runs"])  # the type only, never the message
    assert results["runs"]["number"] == 1 and results["runs"]["earlier"] == []
    md = (repo / "benchmarks" / "RESULTS.md").read_text(encoding="utf-8")
    assert "did not finish" in md and "`RuntimeError`" in md
    assert invoke(run_module, repo, "--check")[0] == 0


def test_a_changed_library_is_refused_by_full_and_reported_by_check(
    run_module: ModuleType, repo: Path, dataset: Synthetic, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert invoke(run_module, repo, "--freeze")[0] == 0
    code, text = invoke(run_module, repo, "--check")
    assert code == 0 and "libraries: UNCHANGED" in text, text
    real = run_module.library_versions()

    def changed() -> dict[str, str]:
        return {**real, "closed-loop-v2 code_sha256": "0" * 64}

    monkeypatch.setattr(run_module, "library_versions", changed)
    code, text = invoke(run_module, repo, "--full")
    assert code == 1 and "library differs from the freeze" in text, text
    assert "closed-loop-v2 code_sha256" in text and "closed-loop code_sha256" not in text
    assert kinds(repo) == ["freeze"]  # refused before any read: no line
    code, text = invoke(run_module, repo, "--check")
    assert code == 0 and "libraries: CHANGED" in text and "closed-loop-v2 code_sha256" in text


def test_library_changes_lists_what_differs_and_everything_when_none_was_kept() -> None:
    mod = load_run_module()
    now = {k: "x" for k in mod.LIBRARY_KEYS}
    assert mod.library_changes({"versions": dict(now)}, now) == []
    assert mod.library_changes({"versions": {**now, "closed-loop": "y"}}, now) == ["closed-loop"]
    assert mod.library_changes({}, now) == list(mod.LIBRARY_KEYS)
    assert mod.library_changes({"versions": {k: None for k in now}}, now) == list(mod.LIBRARY_KEYS)


def test_any_error_before_the_held_out_read_is_not_a_run_and_writes_no_line(
    run_module: ModuleType, repo: Path, dataset: Synthetic, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ValueError while fitting (not one of the data errors) is the same: nothing was read."""
    assert invoke(run_module, repo, "--freeze")[0] == 0

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("a bug while fitting")

    monkeypatch.setattr(run_module, "fit_condition", boom)
    with pytest.raises(ValueError):
        invoke(run_module, repo, "--full")
    assert kinds(repo) == ["freeze"]


RESERVED = ("kind", "hash", "prev_hash", "utc", "seq", "heldout_evaluations")


def _rewrite_ledger(path: Path, entries: list[dict[str, Any]]) -> None:
    """Rebuild a ledger whose entries are ``entries`` (kind and fields), with fresh hashes."""
    path.unlink()
    ledger = Ledger(path)
    for e in entries:
        fields = {k: v for k, v in e.items() if k not in RESERVED}
        ledger.append(e["kind"], **fields)


def _matching_state(run_module: ModuleType, repo: Path) -> dict[str, Any]:
    """Turn the copied full run into one whose anchors all match, as a faithful rewrite.

    The anchors take the run's own values, so the table has no mismatch and the labels follow from
    the intervals; the freeze, the ``heldout-use`` and ``full`` lines and results.json are re-sealed
    with the new anchors hash. Returns the new results.
    """
    path = repo / "benchmarks" / "results.json"
    results = json.loads(path.read_text(encoding="utf-8"))
    doc = json.loads((repo / "benchmarks" / "anchors.json").read_text(encoding="utf-8"))
    for a in doc["anchors"]:
        a["value"] = anchors_mod.anchor_value(results, a["pointer"], a["reduce"])
    assert all(a["value"] is not None for a in doc["anchors"]), [
        a["id"] for a in doc["anchors"] if a["value"] is None
    ]
    doc["content_sha256"] = anchors_mod.content_digest(doc)
    write_anchors(repo, doc)
    new_anchors_hash = file_sha256(repo / "benchmarks" / "anchors.json")
    rows = anchors_mod.compare(results, doc)
    assert not anchors_mod.has_mismatch(rows)
    results["anchors"]["mismatch"] = False
    results["anchors"]["rows"] = [r.to_dict() for r in rows]
    results["hashes"]["anchors_sha256"] = new_anchors_hash
    for c in results["claims"]:
        if c["primary"]:
            c["anchor_mismatch"] = False
            c["verdict"] = run_module.verdict_of_claim(c)
    _publish(run_module, repo, results, new_anchors_hash)
    return results


def _publish(
    run_module: ModuleType, repo: Path, results: dict[str, Any], anchors_hash: str | None = None
) -> None:
    """Write ``results`` as every published file and re-seal the ledger around it."""
    text = report.to_json(results)
    path = repo / "benchmarks" / "results.json"
    path.write_text(text, encoding="utf-8", newline="\n")
    (repo / "benchmarks" / "runs" / "results-run-1.json").write_text(
        text, encoding="utf-8", newline="\n"
    )
    _, md, block = run_module.render_documents(text)
    (repo / "benchmarks" / "RESULTS.md").write_text(md, encoding="utf-8", newline="\n")
    readme = (repo / "README.md").read_text(encoding="utf-8")
    (repo / "README.md").write_text(
        report.splice_readme(readme, block), encoding="utf-8", newline="\n"
    )
    ledger_path = repo / "benchmarks" / "ledger.jsonl"
    entries = [dict(e) for e in Ledger(ledger_path).entries()]
    for e in entries:
        if anchors_hash is not None and "anchors_sha256" in e:
            e["anchors_sha256"] = anchors_hash
    entries[-1]["results_sha256"] = file_sha256(path)
    entries[-1]["verdicts"] = {
        f"{c['claim']} {c['row']}": c["verdict"] for c in results["claims"] if c["primary"]
    }
    entries[-1]["anchor_mismatch"] = bool(results["anchors"]["mismatch"])
    _rewrite_ledger(ledger_path, entries)


def test_with_matching_anchors_the_labels_come_from_the_intervals(
    run_module: ModuleType, full_copy: Path
) -> None:
    repo = full_copy
    results = _matching_state(run_module, repo)
    code, text = invoke(run_module, repo, "--check")
    assert code == 0 and "results: OK" in text, text
    primary = [c for c in results["claims"] if c["primary"]]
    for c in primary:
        assert c["anchor_mismatch"] is False
        assert c["verdict"] == run_module.verdict_of_claim(c)
    # an interval moved far across the band, the label left as it was: caught
    gap_claim = next(c for c in results["claims"] if c["primary"] and c["claim"] == "C3-ORACLE")
    moved = json.loads(json.dumps(results))
    target = next(c for c in moved["claims"] if c["primary"] and c["claim"] == "C3-ORACLE")
    shifted = 0.5 if gap_claim["verdict"] != "loss" else 0.0
    for key in ("low", "high", "estimate"):
        target["intervals"]["gap"][key] = shifted + (0.01 if key == "high" else 0.0)
    _publish(run_module, repo, moved)
    path = repo / "benchmarks" / "results.json"
    assert json.loads(path.read_text())["claims"][0]["verdict"] == gap_claim["verdict"]
    code, text = invoke(run_module, repo, "--check")
    assert code == 1 and "stored label" in text, text


def test_a_second_full_run_is_listed_beside_the_first_and_archived(
    run_module: ModuleType, full_copy: Path, dataset: Synthetic
) -> None:
    """A rerun is listed beside the first: archive -2, ``earlier`` holds run 1, check still OK."""
    repo = full_copy
    ledger = Ledger(repo / "benchmarks" / "ledger.jsonl")
    before = [e["kind"] for e in ledger.entries()]
    code, text = invoke(run_module, repo, "--full")
    assert code == 0, text
    after = [e["kind"] for e in Ledger(repo / "benchmarks" / "ledger.jsonl").entries()]
    assert after == [*before, "heldout-use", "full"]
    results = json.loads((repo / "benchmarks" / "results.json").read_text(encoding="utf-8"))
    assert results["runs"]["number"] == 2
    assert results["runs"]["archive"] == "benchmarks/runs/results-run-2.json"
    assert [r["number"] for r in results["runs"]["earlier"]] == [1]
    assert (repo / "benchmarks" / "runs" / "results-run-1.json").is_file()
    assert invoke(run_module, repo, "--check")[0] == 0


# ----------------------------------------------------------------------------- failures


def test_a_full_run_opens_no_nasa_test_file_and_reads_eval_units_once(
    run_module: ModuleType, repo: Path, dataset: Synthetic
) -> None:
    assert invoke(run_module, repo, "--freeze")[0] == 0
    with recording_opens() as opened:
        code, text = invoke(run_module, repo, "--full")
    assert code == 0, text
    assert heldout_names(opened) == []  # no test_FD00x.txt, no RUL_FD00x.txt
    uses = [e for e in Ledger(repo / "benchmarks" / "ledger.jsonl").entries()]
    assert [e["kind"] for e in uses] == ["freeze", "heldout-use", "full"]
    assert uses[1]["what"] == "eval"


@pytest.mark.parametrize("error", [RuntimeError, OSError])
def test_a_failure_after_the_held_out_read_is_recorded_and_raised(
    run_module: ModuleType,
    repo: Path,
    dataset: Synthetic,
    monkeypatch: pytest.MonkeyPatch,
    error: type[Exception],
) -> None:
    assert invoke(run_module, repo, "--freeze")[0] == 0

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise error("something broke")

    monkeypatch.setattr(run_module, "evaluate_condition", boom)
    with pytest.raises(error):
        invoke(run_module, repo, "--full")
    entries = Ledger(repo / "benchmarks" / "ledger.jsonl").entries()
    assert [e["kind"] for e in entries] == ["freeze", "heldout-use", "full-failed"]
    assert entries[-1]["heldout_read"] is True and "something broke" in entries[-1]["error"]
    assert not (repo / "benchmarks" / "results.json").exists()


def test_an_error_before_the_held_out_read_is_not_a_run(
    run_module: ModuleType,
    repo: Path,
    dataset: Synthetic,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert invoke(run_module, repo, "--freeze")[0] == 0

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise OSError("disk went away")

    monkeypatch.setattr(run_module, "fit_condition", boom)
    code, text = invoke(run_module, repo, "--full")
    assert code == 4 and "not run" in text and "disk went away" in text, text
    assert kinds(repo) == ["freeze"]


def test_a_pause_while_fitting_writes_no_ledger_line(
    run_module: ModuleType, repo: Path, dataset: Synthetic
) -> None:
    assert invoke(run_module, repo, "--freeze")[0] == 0
    calls = {"n": 0}

    def reader() -> float:
        calls["n"] += 1
        return 40.0 if calls["n"] <= 2 else 95.0  # fine at the start, then over the limit

    code, text = invoke(run_module, repo, "--full", reader=reader)
    assert code == 3 and "paused before any held-out read" in text, text
    assert kinds(repo) == ["freeze"]


def test_a_pause_after_the_held_out_read_is_recorded(
    run_module: ModuleType, repo: Path, dataset: Synthetic
) -> None:
    assert invoke(run_module, repo, "--freeze")[0] == 0
    ledger = repo / "benchmarks" / "ledger.jsonl"

    def reader() -> float:
        read = ledger.exists() and any(e["kind"] == "heldout-use" for e in Ledger(ledger).entries())
        return 95.0 if read else 40.0

    code, text = invoke(run_module, repo, "--full", reader=reader)
    assert code == 3 and "paused and recorded" in text, text
    assert kinds(repo) == ["freeze", "heldout-use", "full-failed"]


def test_a_gate_with_a_changed_file_keeps_the_held_out_data_closed(
    run_module: ModuleType, repo: Path, dataset: Synthetic, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The code runs a full run only when the files match the freeze; if one changes between the
    check and the read (here: the code root, edited as the run starts), the gate refuses and no
    row is parsed. A second freeze line does not reopen it."""
    assert invoke(run_module, repo, "--freeze")[0] == 0
    original = run_module.full_sets

    def edit_then_open(access: Any) -> Any:
        (repo / "closed_loop_v3" / "mod.py").write_text("x = 3\n", encoding="utf-8")
        return original(access)

    monkeypatch.setattr(run_module, "full_sets", edit_then_open)
    code, text = invoke(run_module, repo, "--full")
    assert code == 4 and "held out" in text, text
    assert kinds(repo) == ["freeze"]  # the read was refused before its ledger line


# ----------------------------------------------------------------------------- quick


def test_quick_writes_no_ledger_line_and_opens_no_held_out_file(
    run_module: ModuleType, repo: Path, dataset: Synthetic
) -> None:
    with recording_opens() as opened:
        code, text = invoke(run_module, repo, "--quick")
    assert code == 0, text
    assert text.count("QUICK RUN, NOT A RESULT") >= 2
    assert not (repo / "benchmarks" / "ledger.jsonl").exists()
    assert heldout_names(opened) == []
    quick = json.loads((repo / "benchmarks" / ".cache" / "quick.json").read_text(encoding="utf-8"))
    assert quick["mode"] == "quick" and quick["anchors"] == {"compared": False}
    assert quick["seeds"]["v2_key"] == "quick" and quick["seeds"]["v3_key"] == "quick"
    assert all(c["anchor_mismatch"] is False for c in quick["claims"])
    md = (repo / "benchmarks" / ".cache" / "quick.md").read_text(encoding="utf-8")
    assert "QUICK RUN, NOT A RESULT" in md
    assert "timing " in text  # stage timings are reported
    assert not (repo / "benchmarks" / "results.json").exists()


def test_quick_refuses_at_high_commit_charge(run_module: ModuleType, repo: Path) -> None:
    code, text = invoke(run_module, repo, "--quick", reader=lambda: 95.0)
    assert code == 3 and "refused" in text


def test_quick_without_data_is_not_run(run_module: ModuleType, repo: Path) -> None:
    code, text = invoke(run_module, repo, "--quick")
    assert code == 4 and "not run" in text, text
    assert not (repo / "benchmarks" / ".cache").exists()


def test_quick_split_is_fixed_by_unit_number(run_module: ModuleType) -> None:
    """v0.2's re-split rule: a hash of subset and unit, the same for every run."""
    roles = [run_module.quick_role("FD001", u) for u in range(1, 400)]
    assert set(roles) == {"fit", "calib", "eval"}
    assert roles == [run_module.quick_role("FD001", u) for u in range(1, 400)]
    share = {r: roles.count(r) / len(roles) for r in set(roles)}
    assert abs(share["fit"] - 0.5) < 0.08 and abs(share["calib"] - 0.25) < 0.08
