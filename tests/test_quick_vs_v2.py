"""On the real DEV units, v0.3's ``--quick`` reproduces v0.2's own ``--quick`` for V1, V2L and V3L.

Both pipelines run in this process on a temporary root. Only development units are read (the quick
run re-splits them); no calib, eval or NASA test unit is opened. Skipped when the C-MAPSS files or
the v0.2 checkout are not there. The comparison is of the estimates (the means), to within 1e-12
(the two sums differ in the last bits, which is far inside the registered anchor tolerance of 1e-9):
the intervals differ by design, because v0.3's betting interval reads its values in a seeded order.
"""

from __future__ import annotations

import importlib.util
import io
import json
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from _repo3 import REPO, load_run_module

V2 = REPO.parent / "closed-loop-v2"

pytestmark = [
    pytest.mark.data,
    pytest.mark.slow,
    pytest.mark.skipif(
        not (V2 / "benchmarks" / "run.py").is_file(), reason="the v0.2 checkout is not beside"
    ),
]


TOLERANCE = 1e-12  # the two sums differ in the last bits; the registered anchor tolerance is 1e-9


def same(a: Any, b: Any) -> bool:
    """Equal to within TOLERANCE; lists and dicts are compared item by item (None equals None)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    if a is None or b is None:
        return a is None and b is None
    return bool(abs(a - b) <= TOLERANCE)


def _load_v2_run() -> ModuleType:
    path = V2 / "benchmarks" / "run.py"
    spec = importlib.util.spec_from_file_location("closed_loop_v2_bench_run_for_v3", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _quick(module: ModuleType, root: Path) -> dict[str, Any]:
    out = io.StringIO()
    code = module.main(["--root", str(root), "--quick"], out=out, commit_reader=lambda: 40.0)
    assert code == 0, out.getvalue()[-2000:]
    return json.loads((root / "benchmarks" / ".cache" / "quick.json").read_text(encoding="utf-8"))


def test_v3_quick_reproduces_v2_quick_for_v1_v2l_and_v3l(tmp_path: Path) -> None:
    root3 = tmp_path / "v3"
    (root3 / "benchmarks").mkdir(parents=True)
    (root3 / "data").mkdir()
    shutil.copy(REPO / "benchmarks" / "anchors.json", root3 / "benchmarks" / "anchors.json")
    shutil.copy(REPO / "data" / "MANIFEST.json", root3 / "data" / "MANIFEST.json")
    root2 = tmp_path / "v2"
    (root2 / "benchmarks").mkdir(parents=True)
    shutil.copy(V2 / "benchmarks" / "tuned.json", root2 / "benchmarks" / "tuned.json")
    # v0.2's quick run hashes its code roots (copied FROM the checkout; the checkout is not written)
    shutil.copy(V2 / "benchmarks" / "run.py", root2 / "benchmarks" / "run.py")
    shutil.copytree(
        V2 / "closed_loop_v2",
        root2 / "closed_loop_v2",
        ignore=shutil.ignore_patterns("__pycache__"),
    )

    before = list(sys.path)
    try:
        v3 = _quick(load_run_module(), root3)
        v2 = _quick(_load_v2_run(), root2)
    finally:
        sys.path[:] = before

    assert v3["mode"] == v2["mode"] == "quick"
    assert v3["conditions"]["nominal"]["eval_units"] == v2["conditions"]["nominal"]["eval_units"]
    for cond in ("nominal", "shifted"):
        c3, c2 = v3["conditions"][cond], v2["conditions"][cond]
        for method in ("V1", "V2L", "V3L"):
            for loop in ("open", "closed"):
                a, b = c3["cells"][method][loop], c2["cells"][method][loop]
                assert same(a["coverage_lo"]["estimate"], b["coverage_lo"]["estimate"]), (
                    cond,
                    method,
                    loop,
                )
                assert a["stratum_units"] == b["stratum_units"]
                assert same(
                    a["stratum_coverage_lo"]["estimate"], b["stratum_coverage_lo"]["estimate"]
                )
            g3, g2 = c3["gap_b"][method], c2["gap_b"][method]
            assert same(g3["pooled"]["estimate"], g2["pooled"]["estimate"]), (cond, method)
            assert same(g3["stratum"]["estimate"], g2["stratum"]["estimate"])
            assert g3["stratum_units"] == g2["stratum_units"]
        for method in ("V2L", "V3L"):
            assert same(
                c3["methods"][method]["final_alpha_t"], c2["methods"][method]["final_alpha_t"]
            )
