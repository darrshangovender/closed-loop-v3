"""Helpers for the tests that run ``benchmarks/run.py`` on a miniature repository.

Nothing here reads the real data. ``mini_repo`` builds, under a temporary directory, a package, a
copy of ``run.py``, a pre-registration that ends with the registered-values table the code prints,
an ``anchors.json`` of made-up values (every spec of ``anchors.anchor_specs``) and a manifest.
``synthetic_dataset`` writes four subsets of synthetic C-MAPSS files in the real layout and wires
them in as the data and the manifest in use, so the held-out gate treats them as synthetic.
"""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from closed_loop.audit.ledger import Ledger
from closed_loop.audit.prereg import file_sha256
from closed_loop_v2.data import paths
from closed_loop_v2.data.roles import UNITS_PER_FILE
from closed_loop_v2.types import SUBSETS
from synthetic_cmapss import Synthetic, rows_text, rul_values

from closed_loop_v3 import anchors as anchors_mod
from closed_loop_v3 import report

REPO = Path(__file__).resolve().parents[1]
RUN_PY = REPO / "benchmarks" / "run.py"
PREREG = "# Pre-registration (test copy)\n\nClaims C3-ORACLE, C3-CAUSE, C3-RTR.\n"
README = f"# Test\n\nIntro.\n\n{report.README_BEGIN}\nnothing yet\n{report.README_END}\n\nEnd.\n"
TUNED_EST = {
    "window": 5,
    "cap": 125.0,
    "s_min": 1.0,
    "max_iter": 8,
    "learning_rate": 0.2,
    "max_leaf_nodes": 8,
    "min_samples_leaf": 3,
}
H, STRATUM_M = 3.0, 100.0
N_TRAIN, N_TEST = 30, 6
MANIFEST_TEXT = json.dumps({"files": {}})
V2_PREREG = "b" * 64


def anchors_doc(
    manifest_sha256: str,
    design: dict[str, Any],
    *,
    values: dict[str, float] | None = None,
    default: float = 0.5,
) -> dict[str, Any]:
    """A well-formed anchors document: every registered anchor, value ``default`` unless given."""
    values = values or {}
    doc: dict[str, Any] = {
        "schema": anchors_mod.SCHEMA,
        "source": {
            "repository": "closed-loop-v2",
            "tag": "v0.2.0",
            "prereg_sha256": V2_PREREG,
            "tuned_sha256": "c" * 64,
            "manifest_sha256": manifest_sha256,
            "ledger_head": "d" * 64,
            "results_sha256": "e" * 64,
        },
        "tuned": {"estimator": dict(TUNED_EST), "h": H, "stratum_m": STRATUM_M},
        "design": design,
        "anchors": [
            {"id": i, "pointer": p, "reduce": r, "value": values.get(i, default)}
            for i, p, r in anchors_mod.anchor_specs()
        ],
    }
    doc["content_sha256"] = anchors_mod.content_digest(doc)
    return doc


def shared_design(run_module: ModuleType) -> dict[str, Any]:
    """The design constants ``anchors.json`` must agree with, from the module's ``DESIGN``."""
    d = run_module.DESIGN
    return {name: getattr(d, name) for name in run_module.SHARED_WITH_V2}


def invoke(module: ModuleType, repo: Path, *argv: str, reader: Any = None) -> tuple[int, str]:
    out = io.StringIO()
    code = module.main(
        ["--root", str(repo), *argv],
        out=out,
        commit_reader=reader if reader is not None else (lambda: 40.0),
    )
    return code, out.getvalue()


def kinds(repo: Path) -> list[str]:
    return [e["kind"] for e in Ledger(repo / "benchmarks" / "ledger.jsonl").entries()]


def write_anchors(repo: Path, doc: dict[str, Any]) -> None:
    (repo / "benchmarks" / "anchors.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")


def mini_repo(
    root: Path,
    module: ModuleType,
    *,
    values: dict[str, float] | None = None,
    prereg: str = PREREG,
) -> Path:
    """A miniature repository under ``root`` that ``--freeze`` accepts."""
    (root / "closed_loop_v3").mkdir(parents=True)
    (root / "closed_loop_v3" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (root / "benchmarks").mkdir()
    shutil.copy(RUN_PY, root / "benchmarks" / "run.py")
    (root / "docs").mkdir()
    (root / "data").mkdir()
    (root / "data" / "MANIFEST.json").write_text(MANIFEST_TEXT, encoding="utf-8")
    doc = anchors_doc(
        file_sha256(root / "data" / "MANIFEST.json"), shared_design(module), values=values
    )
    write_anchors(root, doc)
    code, table = invoke(module, root, "--registered-table")
    assert code == 0, table
    (root / "docs" / "PREREGISTRATION.md").write_bytes((prereg + "\n" + table).encode())
    (root / "README.md").write_bytes(README.encode())
    return root


def synthetic_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Synthetic:
    """Synthetic files for all four subsets, in the real layout, wired in as the data in use."""
    synth = Synthetic(tmp_path / "cmapss")
    synth.directory.mkdir()
    for i, subset in enumerate(SUBSETS):
        rng = np.random.default_rng(40 + i)
        train = "".join(rows_text(u, 12 + u % 9, rng) for u in range(1, N_TRAIN + 1))
        test = "".join(rows_text(u, 5 + u % 4, rng) for u in range(1, N_TEST + 1))
        synth.write(f"train_{subset}.txt", train.encode("ascii"))
        synth.write(f"test_{subset}.txt", test.encode("ascii"))
        rul = "".join(f"{v}\r\n" for v in rul_values(N_TEST))
        synth.write(f"RUL_{subset}.txt", rul.encode("ascii"))
        monkeypatch.setitem(UNITS_PER_FILE["train"], subset, N_TRAIN)
        monkeypatch.setitem(UNITS_PER_FILE["test"], subset, N_TEST)
    synth.write("readme.txt", b"synthetic stand-in\r\n")
    monkeypatch.setattr(paths, "manifest", synth.manifest)
    monkeypatch.setenv(paths.DATA_ENV, str(synth.directory))
    return synth


MODULE_NAME = "closed_loop_v3_bench_run"


def load_run_module() -> ModuleType:
    """``benchmarks/run.py`` loaded once under one name, shared by every test that needs it."""
    import importlib.util
    import sys

    if MODULE_NAME in sys.modules:
        return sys.modules[MODULE_NAME]
    spec = importlib.util.spec_from_file_location(MODULE_NAME, RUN_PY)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


def small_design(module: ModuleType) -> Any:
    """A design small enough for synthetic data: 4 engines, 3 orders, 3 blocks, a wide stratum."""
    return module.Design(k=4, r=3, stratum_m=STRATUM_M, n_blocks=3)


def synthetic_full(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any], str]:
    """One full run on synthetic data in a miniature repository (made-up anchors, so a mismatch).

    Returns the repository, the parsed ``results.json`` and the text the run printed. Every patch
    it makes is undone before it returns.
    """
    from closed_loop_v2.data import load

    module = load_run_module()
    mp = pytest.MonkeyPatch()
    tmp = tmp_path_factory.mktemp("full")
    try:
        mp.setattr(module, "DESIGN", small_design(module))
        synthetic_dataset(tmp, mp)
        repo = mini_repo(tmp / "repo", module)
        assert invoke(module, repo, "--freeze")[0] == 0
        code, text = invoke(module, repo, "--full")
        assert code == 0, text
        results = json.loads((repo / "benchmarks" / "results.json").read_text(encoding="utf-8"))
    finally:
        mp.undo()
        load.clear_cache()
    return repo, results, text
