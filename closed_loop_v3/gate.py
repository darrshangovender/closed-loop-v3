"""The held-out gate of v0.3: the evaluation units, behind v0.3's own freeze.

v0.2's ``HeldoutAccess`` is bound to v0.2's ledger and pre-registration, so v0.3 has its own.
``HeldoutAccess3`` hands out the evaluation units of the training files (the units whose role,
from v0.2's keyed hash ``role_of``, is ``"eval"``) and nothing else: it has no method that opens
NASA's test files, and v0.3 does not read them. Development and calibration units come from v0.2's
``development_units``, which cannot return an evaluation unit.

It opens only when **v0.3's own ledger's first ``freeze`` entry** records all of

* ``prereg_sha256``: the pre-registration, as the file is now;
* ``code_sha256``: ``closed_loop_v3/`` plus ``benchmarks/run.py`` (v0.2 let a changed code hash
  through with a warning; v0.3 does not, so the code that runs is the code that was frozen);
* ``anchors_sha256``: ``benchmarks/anchors.json``;
* ``manifest_sha256``: ``data/MANIFEST.json``, the checksums the data files are read against;

and each equals the file's hash now. An entry that lacks one of the four does not open the gate.
Only the **first** freeze counts, so a second freeze does not reopen a gate an edit has closed.

**Bound to this repository** (the finding of v0.2's review that any ledger handed to the gate opened
it): when the manifest in use is this repository's own ``data/MANIFEST.json``, that is, when the
files read would be NASA's, the ledger must be ``benchmarks/ledger.jsonl``, the pre-registration
``docs/PREREGISTRATION.md``, the anchors ``benchmarks/anchors.json``, the code roots the
repository's own and the manifest the repository's own. A scratch ledger holding a freeze line
cannot open real data, and every real read lands in the one ledger that is published. Tests that
swap in a synthetic manifest may use temporary files.

**A ledger line before each read.** ``eval_units`` appends a ``heldout-use`` entry (``n=1``, what,
subsets, unit count and the four hashes) before any data file is opened, so a read that fails
afterwards still counts.

What this guards: a code path that goes through ``HeldoutAccess3`` gets no held-out rows before a
matching freeze, and every read it makes is on the ledger. It does not stop someone who opens the
raw files directly.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from closed_loop.audit.ledger import Ledger, LedgerError
from closed_loop.audit.prereg import code_sha256, file_sha256, prereg_sha256
from closed_loop_v2.data import paths
from closed_loop_v2.data.errors import HeldoutError
from closed_loop_v2.data.parse import parse_training
from closed_loop_v2.data.paths import data_dir, read_verified
from closed_loop_v2.data.roles import UNITS_PER_FILE, check_subsets, role_of
from closed_loop_v2.types import SUBSETS, Role, Trajectory

from closed_loop_v3 import audit

__all__ = ["HASH_KEYS", "HeldoutAccess3", "HeldoutError", "current_hashes"]

_EVAL_ONLY: tuple[Role, ...] = ("eval",)
HASH_KEYS: tuple[str, ...] = ("prereg_sha256", "code_sha256", "anchors_sha256", "manifest_sha256")


def current_hashes(
    prereg_path: Path,
    anchors_path: Path,
    code_roots: Sequence[Path],
    manifest_path: Path,
) -> dict[str, str | None]:
    """The four hashes a freeze records, as the files are now (``None`` for a missing file).

    ``code_sha256`` is ``None`` when a code root is missing or holds no code.
    """

    def of(fn: Any, path: Path) -> str | None:
        return str(fn(path)) if Path(path).is_file() else None

    try:
        code: str | None = code_sha256(list(code_roots))
    except (FileNotFoundError, ValueError):
        code = None
    return {
        "prereg_sha256": of(prereg_sha256, prereg_path),
        "code_sha256": code,
        "anchors_sha256": of(file_sha256, anchors_path),
        "manifest_sha256": of(file_sha256, manifest_path),
    }


class HeldoutAccess3:
    """Gate and meter for the evaluation units, bound to one ledger and one set of hashed files."""

    def __init__(
        self,
        ledger: Ledger,
        prereg_path: Path,
        anchors_path: Path,
        *,
        code_roots: Sequence[Path] | None = None,
        manifest_path: Path | None = None,
    ) -> None:
        self.ledger = ledger
        self.prereg_path = Path(prereg_path)
        self.anchors_path = Path(anchors_path)
        self.code_roots = tuple(Path(p) for p in (code_roots or audit.code_roots()))
        self.manifest_path = Path(manifest_path) if manifest_path else audit.MANIFEST_PATH

    # ------------------------------------------------------------------ the binding

    def _real_manifest_in_use(self) -> bool:
        """True when the manifest in use is this repository's own: the files read would be real.

        If either manifest cannot be read the answer is True, so the stricter rule applies.
        """
        audit.bind_manifest()
        try:
            real = json.loads(audit.MANIFEST_PATH.read_text(encoding="utf-8"))["files"]
            in_use = paths.manifest()["files"]
        except Exception:  # an unreadable manifest, or none in use: the stricter rule applies
            return True
        return bool(in_use == real)

    def _check_bound_to_repository(self) -> None:
        """With real data, refuse any ledger or hashed file other than the repository's own."""
        if not self._real_manifest_in_use():
            return
        same = {
            "ledger": Path(self.ledger.path).resolve() == audit.LEDGER.resolve(),
            "pre-registration": self.prereg_path.resolve() == audit.PREREG.resolve(),
            "anchors": self.anchors_path.resolve() == audit.ANCHORS.resolve(),
            "manifest": self.manifest_path.resolve() == audit.MANIFEST_PATH.resolve(),
            "code roots": tuple(p.resolve() for p in self.code_roots)
            == tuple(p.resolve() for p in audit.code_roots()),
        }
        wrong = [name for name, ok in same.items() if not ok]
        if wrong:
            raise HeldoutError(
                "real held-out data opens only against the repository's own ledger "
                f"({audit.LEDGER.relative_to(audit.REPO).as_posix()}), pre-registration, anchors, "
                f"manifest and code; this HeldoutAccess3 was given another {', '.join(wrong)}"
            )

    # ------------------------------------------------------------------ the freeze

    def _judge(self) -> tuple[list[str], dict[str, str | None]]:
        """Why the gate is closed, and the hashes those reasons were judged on (read once)."""
        self._check_bound_to_repository()
        try:
            entries = self.ledger.entries()
        except LedgerError as exc:
            raise HeldoutError(f"the ledger does not verify: {exc}") from exc
        for name, path in (
            ("pre-registration", self.prereg_path),
            ("anchors", self.anchors_path),
        ):
            if not path.is_file():
                raise HeldoutError(f"cannot read the {name} {path.name}")
        now = current_hashes(
            self.prereg_path, self.anchors_path, self.code_roots, self.manifest_path
        )
        first = next((e for e in entries if e["kind"] == "freeze"), None)
        if first is None:
            return ["the ledger has no freeze entry"], now
        out = []
        for key in HASH_KEYS:
            recorded = first.get(key)
            if recorded is None:
                out.append(f"the first freeze entry does not record {key}")
            elif now[key] is None:
                out.append(f"{key}: the file or code it covers cannot be read")
            elif recorded != now[key]:
                out.append(f"{key} differs from the first freeze entry")
        return out, now

    def problems(self) -> list[str]:
        """Why the gate is closed (empty when it is open).

        A ledger that does not verify, a pre-registration or anchors file that cannot be read and
        a ledger or file other than the repository's own (with real data) raise ``HeldoutError``:
        a quiet answer would hide the cause.
        """
        return self._judge()[0]

    def is_frozen(self) -> bool:
        """True if the verified ledger's first ``freeze`` entry matches all four hashes now."""
        return not self.problems()

    def _open(self, what: str, subsets: tuple[str, ...], units: int) -> None:
        """Refuse unless frozen; otherwise write the ledger line, before any data is read.

        The hashes that are checked are the hashes that are written: they are read once, so a file
        edited between the check and the line cannot be recorded as if it had been frozen.
        """
        found, now = self._judge()
        if found:
            raise HeldoutError(
                f"{what} units are held out: " + "; ".join(found) + ". Only the first freeze "
                "counts, so a file edited after the freeze keeps the held-out data closed."
            )
        self.ledger.append(
            "heldout-use",
            n=1,
            what=what,
            subsets=list(subsets),
            units=units,
            **{k: now[k] for k in HASH_KEYS},
        )

    # ------------------------------------------------------------------ the read

    def eval_units(self, subsets: Sequence[str] = SUBSETS) -> list[Trajectory]:
        """The training units whose role is ``"eval"``, in unit order, from ``subsets``."""
        chosen = check_subsets(subsets)
        n_eval = sum(
            role_of(s, unit) == "eval"
            for s in chosen
            for unit in range(1, UNITS_PER_FILE["train"][s] + 1)
        )
        self._open("eval", chosen, n_eval)
        audit.bind_manifest()
        directory = data_dir()
        out: list[Trajectory] = []
        for subset in chosen:
            name = f"train_{subset}.txt"
            data = read_verified(directory, name)
            parsed = parse_training(data, name, subset, UNITS_PER_FILE["train"][subset], _EVAL_ONLY)
            out.extend(parsed["eval"])
        return out
