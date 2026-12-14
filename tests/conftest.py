"""Shared pytest setup.

Tests marked ``data`` need the real C-MAPSS files and are skipped when they are absent. The
synthetic-file helpers of ``tests/data`` are importable by name in every test module.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from closed_loop_v2.data.paths import DATA_ENV, data_available

from closed_loop_v3.audit import bind_manifest

sys.path.insert(0, str(Path(__file__).resolve().parent / "data"))


# tests of benchmarks/run.py that use one of these fixtures run the pipeline (3 to 10 s each)
PIPELINE_FIXTURES = {"dataset", "full_state", "full_copy", "synthetic_full"}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        module = getattr(item, "module", None)
        if getattr(module, "__name__", "") == "test_run3" and PIPELINE_FIXTURES & set(
            getattr(item, "fixturenames", ())
        ):
            item.add_marker(pytest.mark.slow)
    bind_manifest()  # the v0.2 wheel carries no manifest: use this repository's own
    if data_available():
        return
    skip = pytest.mark.skip(reason=f"C-MAPSS files not found ({DATA_ENV} or data/cmapss)")
    for item in items:
        if item.get_closest_marker("data") is not None:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def synthetic_full(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, dict[str, object], str]:
    """One synthetic full run (see ``_repo3.synthetic_full``), made once per test session."""
    from _repo3 import synthetic_full as run

    return run(tmp_path_factory)
