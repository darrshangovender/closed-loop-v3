"""Paths and helpers for the audit trail, built on closed-loop v0.1's ``closed_loop.audit``.

v0.1 supplies the hash-chained ``Ledger``, the pre-registration and code hashes, the heavy-run lock
and the commit-charge guard. This module fixes where v0.3 keeps its own records and which files its
code hash covers (all of ``closed_loop_v3/`` plus ``benchmarks/run.py``).

The shared heavy-run lock is a file whose path comes from the environment variable
``CLOSED_LOOP_V3_LOCK``. With it unset there is no shared lock, and the commit-charge guard still
applies. ``REPO`` is found from this file, so the package needs a source checkout (an editable
install).

**The data manifest.** v0.2's data layer looks for ``data/MANIFEST.json`` beside its own package,
and a package installed from a git tag does not carry that file. v0.3 keeps the same file (its
SHA-256 is the ``manifest_sha256`` v0.2's freeze recorded) under its own ``data/`` and
``bind_manifest`` points v0.2's loader at it.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

from closed_loop.audit.guard import (
    GuardError,
    HeavyRunLock,
    commit_charge_percent,
    require_headroom,
)
from closed_loop.audit.prereg import code_sha256

__all__ = [
    "ANCHORS",
    "CACHE",
    "LEDGER",
    "LOCK_ENV",
    "MANIFEST_PATH",
    "PREREG",
    "REPO",
    "RESULTS",
    "GuardError",
    "bind_manifest",
    "code_roots",
    "code_sha256_v3",
    "heavy_lock_path",
    "heavy_run",
]

REPO = Path(__file__).resolve().parents[1]
PREREG = REPO / "docs" / "PREREGISTRATION.md"
ANCHORS = REPO / "benchmarks" / "anchors.json"
LEDGER = REPO / "benchmarks" / "ledger.jsonl"
RESULTS = REPO / "benchmarks" / "results.json"
CACHE = REPO / "benchmarks" / ".cache"
MANIFEST_PATH = REPO / "data" / "MANIFEST.json"
LOCK_ENV = "CLOSED_LOOP_V3_LOCK"


def code_roots(repo: Path = REPO) -> tuple[Path, Path]:
    """The files the code hash covers under ``repo``: the package and ``benchmarks/run.py``."""
    return (repo / "closed_loop_v3", repo / "benchmarks" / "run.py")


def code_sha256_v3() -> str:
    """The code hash the ledger records: all of ``closed_loop_v3/`` plus ``benchmarks/run.py``.

    ``FileNotFoundError`` if ``benchmarks/run.py`` does not exist yet.
    """
    return code_sha256(list(code_roots()))


def bind_manifest() -> None:
    """Point v0.2's data layer at this repository's ``data/MANIFEST.json``.

    v0.2 reads ``closed_loop_v2.data.paths.MANIFEST_PATH`` at each call (its ``manifest()`` caches
    the parse), so the module variable is set and the cache cleared. Safe to call twice. A test
    that has replaced ``manifest`` with a synthetic one is left alone, apart from the path.
    """
    from closed_loop_v2.data import paths

    if paths.MANIFEST_PATH != MANIFEST_PATH:
        paths.MANIFEST_PATH = MANIFEST_PATH
        clear = getattr(paths.manifest, "cache_clear", None)
        if clear is not None:
            clear()


def heavy_lock_path() -> Path | None:
    """The shared heavy-run lock file named by ``CLOSED_LOOP_V3_LOCK``, or ``None`` if unset."""
    value = os.environ.get(LOCK_ENV, "").strip()
    return Path(value) if value else None


def heavy_run(
    owner: str,
    task: str,
    *,
    reader: Callable[[], float | None] = commit_charge_percent,
) -> AbstractContextManager[object]:
    """Context for a heavy run: the commit-charge guard, then the shared lock if one is set.

    Raises ``GuardError`` (before taking any lock) when the commit charge is at or above the 88%
    limit, and again when the lock file is held or stale. The lock file is removed on exit if this
    call created it. ``reader`` is the commit-charge source; tests replace it.
    """
    require_headroom(reader)
    path = heavy_lock_path()
    if path is None:
        return nullcontext()
    return HeavyRunLock(path, owner, task)
