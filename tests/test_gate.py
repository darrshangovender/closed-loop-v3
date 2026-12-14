"""The held-out gate: eval units only, behind this repository's own freeze, metered by a ledger."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest
from _repo3 import synthetic_dataset
from closed_loop.audit.ledger import Ledger
from closed_loop_v2.data import load, paths
from closed_loop_v2.data.errors import HeldoutError
from closed_loop_v2.data.roles import UNITS_PER_FILE, role_of
from closed_loop_v2.types import SUBSETS
from synthetic_cmapss import Synthetic, heldout_names, recording_opens

from closed_loop_v3 import audit, gate
from closed_loop_v3.gate import HASH_KEYS, HeldoutAccess3, current_hashes


@pytest.fixture(autouse=True)
def _fresh_cache() -> None:
    load.clear_cache()


@pytest.fixture
def files(tmp_path: Path) -> dict[str, Path]:
    """A pre-registration, an anchors file, a code root and a manifest, all under ``tmp_path``."""
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    out = {
        "prereg": root / "PREREGISTRATION.md",
        "anchors": root / "anchors.json",
        "manifest": root / "MANIFEST.json",
        "code": root / "pkg",
        "ledger": root / "ledger.jsonl",
    }
    out["prereg"].write_text("# claims\n", encoding="utf-8")
    out["anchors"].write_text(json.dumps({"a": 1}), encoding="utf-8")
    out["manifest"].write_text(json.dumps({"files": {}}), encoding="utf-8")
    (out["code"] / "mod.py").write_text("x = 1\n", encoding="utf-8")
    return out


@pytest.fixture
def dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Synthetic:
    return synthetic_dataset(tmp_path, monkeypatch)


def access(files: dict[str, Path]) -> HeldoutAccess3:
    return HeldoutAccess3(
        Ledger(files["ledger"]),
        files["prereg"],
        files["anchors"],
        code_roots=[files["code"]],
        manifest_path=files["manifest"],
    )


def hashes(files: dict[str, Path]) -> dict[str, str | None]:
    return current_hashes(files["prereg"], files["anchors"], [files["code"]], files["manifest"])


def freeze(files: dict[str, Path], **override: object) -> None:
    fields = {**hashes(files), **override}
    Ledger(files["ledger"]).append("freeze", **{k: v for k, v in fields.items() if v != "DROP"})


def kinds(files: dict[str, Path]) -> list[str]:
    return [e["kind"] for e in Ledger(files["ledger"]).entries()]


# ----------------------------------------------------------------------------- what it hands out


def test_the_gate_has_no_way_to_open_nasa_test_files() -> None:
    public = [n for n in dir(HeldoutAccess3) if not n.startswith("_")]
    assert "eval_units" in public
    assert not any("test" in n for n in public), public
    source = inspect.getsource(gate)
    assert "parse_test" not in source and "RUL_" not in source and "test_{" not in source


def test_it_hands_out_the_eval_units_of_the_training_files_only(
    files: dict[str, Path], dataset: Synthetic
) -> None:
    freeze(files)
    gate_ = access(files)
    assert gate_.is_frozen()
    with recording_opens() as opened:
        units = gate_.eval_units()
    assert heldout_names(opened) == []  # no test_FD00x.txt, no RUL_FD00x.txt
    want = [
        (s, u)
        for s in SUBSETS
        for u in range(1, UNITS_PER_FILE["train"][s] + 1)
        if role_of(s, u) == "eval"
    ]
    assert [(t.subset, t.unit) for t in units] == want and units
    only = gate_.eval_units(["FD001"])
    assert {t.subset for t in only} == {"FD001"}


def test_a_ledger_line_is_written_before_any_data_file_is_read(
    files: dict[str, Path], dataset: Synthetic, monkeypatch: pytest.MonkeyPatch
) -> None:
    freeze(files)
    seen: list[list[str]] = []
    real = gate.read_verified

    def spy(directory: Path, name: str) -> bytes:
        seen.append(kinds(files))  # what the ledger holds at the moment a file is read
        return real(directory, name)

    monkeypatch.setattr(gate, "read_verified", spy)
    access(files).eval_units(["FD001", "FD002"])
    assert seen and all(k == ["freeze", "heldout-use"] for k in seen)
    entries = Ledger(files["ledger"]).entries()
    use = entries[-1]
    assert use["what"] == "eval" and use["n"] == 1 and use["subsets"] == ["FD001", "FD002"]
    assert use["units"] == sum(
        role_of(s, u) == "eval" for s in ("FD001", "FD002") for u in range(1, 31)
    )
    assert {k: use[k] for k in HASH_KEYS} == hashes(files)
    assert Ledger(files["ledger"]).heldout_evaluations() == 1


def test_a_read_that_fails_after_the_line_still_counts(
    files: dict[str, Path], dataset: Synthetic, monkeypatch: pytest.MonkeyPatch
) -> None:
    freeze(files)

    def boom(directory: Path, name: str) -> bytes:
        raise OSError("disk went away")

    monkeypatch.setattr(gate, "read_verified", boom)
    with pytest.raises(OSError):
        access(files).eval_units(["FD001"])
    assert kinds(files) == ["freeze", "heldout-use"]


# ----------------------------------------------------------------------------- when it is closed


def test_without_a_freeze_it_is_closed_and_reads_nothing(
    files: dict[str, Path], dataset: Synthetic
) -> None:
    gate_ = access(files)
    assert gate_.problems() == ["the ledger has no freeze entry"] and not gate_.is_frozen()
    with recording_opens() as opened, pytest.raises(HeldoutError, match="no freeze entry"):
        gate_.eval_units()
    assert not any(Path(p).name.startswith("train_") for p in opened)
    assert not files["ledger"].exists()  # no line: nothing was read


@pytest.mark.parametrize("what", ["prereg", "anchors", "code", "manifest"])
def test_a_file_changed_after_the_freeze_keeps_it_closed(
    files: dict[str, Path], dataset: Synthetic, what: str
) -> None:
    freeze(files)
    assert access(files).is_frozen()
    if what == "prereg":
        files["prereg"].write_text("# claims, edited\n", encoding="utf-8")
    elif what == "anchors":
        files["anchors"].write_text(json.dumps({"a": 2}), encoding="utf-8")
    elif what == "code":
        (files["code"] / "mod.py").write_text("x = 2\n", encoding="utf-8")
    else:
        files["manifest"].write_text(json.dumps({"files": {"a": "b"}}), encoding="utf-8")
    gate_ = access(files)
    key = {
        "prereg": "prereg_sha256",
        "anchors": "anchors_sha256",
        "code": "code_sha256",
        "manifest": "manifest_sha256",
    }[what]
    assert gate_.problems() == [f"{key} differs from the first freeze entry"]
    with recording_opens() as opened, pytest.raises(HeldoutError, match="held out"):
        gate_.eval_units()
    assert not any(Path(p).name.startswith("train_") for p in opened)
    assert kinds(files) == ["freeze"]  # the refusal wrote no line


@pytest.mark.parametrize("key", HASH_KEYS)
def test_a_freeze_that_lacks_one_of_the_four_hashes_does_not_open_it(
    files: dict[str, Path], dataset: Synthetic, key: str
) -> None:
    fields = {k: v for k, v in hashes(files).items() if k != key}
    Ledger(files["ledger"]).append("freeze", **fields)
    gate_ = access(files)
    assert gate_.problems() == [f"the first freeze entry does not record {key}"]
    with pytest.raises(HeldoutError):
        gate_.eval_units()


def test_only_the_first_freeze_counts(files: dict[str, Path], dataset: Synthetic) -> None:
    freeze(files)
    files["prereg"].write_text("# claims, edited\n", encoding="utf-8")
    freeze(files)  # a second freeze that records the edited file
    gate_ = access(files)
    assert not gate_.is_frozen()  # an edit after the first freeze is not forgiven
    with pytest.raises(HeldoutError):
        gate_.eval_units()
    assert kinds(files) == ["freeze", "freeze"]


def test_an_entry_of_another_kind_before_the_freeze_is_not_the_freeze(
    files: dict[str, Path], dataset: Synthetic
) -> None:
    """The first ``freeze`` entry is the one that counts, wherever it sits in the ledger."""
    Ledger(files["ledger"]).append("heldout-use", n=1, what="eval")
    freeze(files)
    gate_ = access(files)
    assert gate_.problems() == [] and gate_.is_frozen()
    assert kinds(files) == ["heldout-use", "freeze"]
    only_a_note = files["ledger"].with_name("only-a-note.jsonl")
    Ledger(only_a_note).append("heldout-use", n=1, what="eval")
    closed = HeldoutAccess3(
        Ledger(only_a_note),
        files["prereg"],
        files["anchors"],
        code_roots=[files["code"]],
        manifest_path=files["manifest"],
    )
    assert closed.problems() == ["the ledger has no freeze entry"]


def test_the_hashes_checked_are_the_hashes_written_and_are_read_once(
    files: dict[str, Path], dataset: Synthetic, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file edited between the check and the ledger line must not be recorded as frozen."""
    freeze(files)
    real = gate.current_hashes
    calls: list[int] = []

    def once_then_edited(*args: object, **kwargs: object) -> dict[str, str | None]:
        calls.append(1)
        out = real(*args, **kwargs)  # type: ignore[arg-type]
        files["prereg"].write_text("# claims, edited after the check\n", encoding="utf-8")
        return out

    monkeypatch.setattr(gate, "current_hashes", once_then_edited)
    access(files).eval_units(["FD001"])
    assert len(calls) == 1
    use = Ledger(files["ledger"]).entries()[-1]
    assert use["prereg_sha256"] == Ledger(files["ledger"]).entries()[0]["prereg_sha256"]


def test_a_missing_file_or_code_closes_it_with_a_reason(
    files: dict[str, Path], dataset: Synthetic
) -> None:
    freeze(files)
    (files["code"] / "mod.py").unlink()
    (files["code"] / "other.txt").write_text("not code", encoding="utf-8")
    assert any("code_sha256" in p for p in access(files).problems())
    h = current_hashes(files["prereg"], files["anchors"], [files["code"]], files["manifest"])
    assert h["code_sha256"] is None and h["prereg_sha256"] and h["anchors_sha256"]
    missing = current_hashes(
        files["prereg"].with_name("none.md"), files["anchors"], [files["code"]], files["manifest"]
    )
    assert missing["prereg_sha256"] is None


def test_an_unreadable_prereg_or_anchors_file_raises(
    files: dict[str, Path], dataset: Synthetic
) -> None:
    freeze(files)
    files["prereg"].unlink()
    with pytest.raises(HeldoutError, match="cannot read the pre-registration"):
        access(files).problems()
    files["prereg"].write_text("# claims\n", encoding="utf-8")
    files["anchors"].unlink()
    with pytest.raises(HeldoutError, match="cannot read the anchors"):
        access(files).problems()


def test_a_ledger_that_does_not_verify_closes_it(
    files: dict[str, Path], dataset: Synthetic
) -> None:
    freeze(files)
    text = files["ledger"].read_text(encoding="ascii")
    files["ledger"].write_text(text.replace('"kind"', '"kinD"'), encoding="ascii")
    with pytest.raises(HeldoutError, match="does not verify"):
        access(files).problems()


# ----------------------------------------------------------------------------- the binding


def test_real_data_opens_only_against_the_repositorys_own_files(
    files: dict[str, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With NASA's manifest in use a scratch ledger (or any other hashed file) is refused, even
    when its freeze line matches: the one published ledger is the only meter."""
    audit.bind_manifest()
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv(paths.DATA_ENV, str(empty))
    freeze(files)
    gate_ = access(files)
    with pytest.raises(HeldoutError, match="repository's own ledger"):
        gate_.problems()
    with pytest.raises(HeldoutError, match="another ledger, pre-registration, anchors"):
        gate_.eval_units()
    assert kinds(files) == ["freeze"]
    # even with the repository's own prereg, anchors, manifest and code, a scratch ledger fails
    own = HeldoutAccess3(
        Ledger(files["ledger"]), audit.PREREG, audit.ANCHORS, code_roots=audit.code_roots()
    )
    with pytest.raises(HeldoutError, match="another ledger"):
        own.problems()


def test_synthetic_manifests_may_use_temporary_files(
    files: dict[str, Path], dataset: Synthetic
) -> None:
    freeze(files)
    assert access(files).problems() == []  # the synthetic manifest differs from NASA's


@pytest.fixture
def real_manifest_in_use(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    audit.bind_manifest()
    empty = tmp_path / "empty-data"
    empty.mkdir()
    monkeypatch.setenv(paths.DATA_ENV, str(empty))


@pytest.mark.parametrize(
    ("swap", "named"),
    [
        ("prereg", "pre-registration"),
        ("anchors", "anchors"),
        ("manifest", "manifest"),
        ("code", "code roots"),
        ("ledger", "ledger"),
    ],
)
def test_with_real_data_each_hashed_file_is_bound_to_the_repository_on_its_own(
    files: dict[str, Path], real_manifest_in_use: None, swap: str, named: str
) -> None:
    """Every one of the five is checked by itself: the others are the repository's own, one is
    not, and the refusal names that one and no other."""
    own = {
        "prereg": audit.PREREG,
        "anchors": audit.ANCHORS,
        "manifest": audit.MANIFEST_PATH,
        "code": None,
        "ledger": audit.LEDGER,
    }
    chosen = {k: (files[k] if k == swap else v) for k, v in own.items()}
    gate_ = HeldoutAccess3(
        Ledger(chosen["ledger"]),
        chosen["prereg"],
        chosen["anchors"],
        code_roots=[files["code"]] if swap == "code" else audit.code_roots(),
        manifest_path=chosen["manifest"],
    )
    with pytest.raises(HeldoutError, match="repository's own ledger") as info:
        gate_.problems()
    message = str(info.value)
    assert message.endswith(f"another {named}"), message


def test_with_real_data_the_repositorys_own_files_pass_the_binding(
    real_manifest_in_use: None,
) -> None:
    """No refusal from the binding for the repository's own five (nothing is read or written)."""
    gate_ = HeldoutAccess3(
        Ledger(audit.LEDGER), audit.PREREG, audit.ANCHORS, code_roots=audit.code_roots()
    )
    gate_._check_bound_to_repository()  # must not raise
