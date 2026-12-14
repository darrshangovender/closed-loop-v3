"""Entry point for closed-loop v0.3: quick run, freeze, full run and check (ADR 0001, section 8).

C-MAPSS is simulated by NASA's C-MAPSS engine model; it is not field data.

    python benchmarks/run.py            the full run (same as --full)
    python benchmarks/run.py --quick    dev units only, re-split; no ledger, no held-out data
    python benchmarks/run.py --freeze   record the pre-registration, anchors, code and manifest
    python benchmarks/run.py --check    verify the ledger, hashes, anchors and documents

The pipeline fits exactly as v0.2 does (the code of ``fit_condition``, ``require_cap``,
``quick_role`` and the unit lists below is v0.2's ``benchmarks/run.py``, same author, MIT; the
fits, the calibration draw and the fleet orders use v0.2's seeds), so V1, V2L and V3L reproduce
v0.2's published numbers (the anchors). It then replays every arm of ADR 0001 section 4 (V1, V2L,
V3L, VO, VR, VP; the step-size variants of V2L, VO and VR) in both loops, builds the claims,
the anchor comparison, the decomposition and the block sensitivity, and writes
``results.json``, ``RESULTS.md`` and the README block.

``--quick`` re-splits the dev units by ``sha256("closed-loop-v2/quick/{subset}/{unit}")`` as v0.2's
quick run does (fit < 0.5, calibration < 0.75, evaluation otherwise), runs the whole pipeline, and
writes ``benchmarks/.cache/quick.json`` and ``benchmarks/.cache/quick.md`` under the banner "QUICK
RUN, NOT A RESULT". It does not open the ledger or a held-out file, does not compare the anchors,
and asserts that ``replay3`` with V2L and V3L equals v0.2's own ``replay`` (every life, every
order, both loops). v0.2's seeds use v0.2's quick key, v0.3's the key ``"quick"``.

``--freeze`` refuses when the ledger has any entry, when ``docs/PREREGISTRATION.md`` is missing,
still carries ``[T]``, ``[R]``, ``DRAFT`` or ``Placeholders:`` or lacks, verbatim, the
registered-values table that ``registered_table`` generates (``--registered-table``, a hidden
flag, prints it and reads no data and no ledger; a refusal prints it too), when
``benchmarks/anchors.json`` does not verify (its content digest, the manifest hash it records,
the registered anchor set) or when ``DESIGN`` disagrees with the design constants stored in it.
It appends ``freeze`` with ``prereg_sha256``, ``anchors_sha256``, ``code_sha256`` and
``manifest_sha256`` (``data/MANIFEST.json``) and the library versions.

``--full`` refuses unless all four hashes equal the freeze entry's (a changed code hash refuses too:
v0.2 let it through with a warning; v0.3's gate does not), the registered table is in the document,
the anchors verify and the README's result markers are intact (exit 4, nothing recorded, if they are
broken). Under the commit-charge guard and the heavy-run lock it fits on dev units (nominal) and on
FD001 and FD002 dev units (shifted), calibrates on calib units, reads the eval units (and nothing
else; v0.3 does not read NASA's test units) through ``closed_loop_v3.gate.HeldoutAccess3``, which
writes a ledger line first, replays, compares the anchors, publishes ``results.json``,
``RESULTS.md``, the README block and ``benchmarks/runs/results-run-{n}.json``, and appends ``full``.
Failure handling is v0.2's: an error before the first held-out read is "not run" (exit 4, no
ledger line), whatever its type; any later error appends ``full-failed`` and re-raises.

``--check`` needs no data. It verifies the ledger chain, ``anchors.json`` (digest, manifest hash,
anchor set), the hashes against the freeze (a changed code hash is reported, not a failure; so
is a changed v0.1 or v0.2 library, which ``--full`` refuses), every ``heldout-use`` line against
the ``full`` or ``full-failed`` line that follows it, the
registered table, the results' sha256 against the last ``full`` entry, regenerates ``RESULTS.md``
and the README block from ``results.json`` and compares them byte for byte, rebuilds every primary
label from its stored intervals (``verdict_of_claim``), and recomputes the anchor comparison from
``results.json`` and ``anchors.json``, and every row's anchor flag.

The heavy-run lock comes from ``--lock`` or ``CLOSED_LOOP_V3_LOCK``; with neither there is no lock,
and the 88% commit-charge guard still applies. ``--root`` (hidden) points at another repository
root, for tests; the data directory comes from ``CLOSED_LOOP_V2_DATA`` (v0.2's loader reads it),
and v0.2's loader is pointed at this repository's ``data/MANIFEST.json``
(``closed_loop_v3.audit.bind_manifest``).

Exit codes: 0 done; 1 a check failed or a run was refused (broken ledger, no freeze, a changed
hashed file, results that do not match their record); 2 usage; 3 refused or paused (commit charge,
lock held); 4 not run (an operational error, such as missing data).

``results.json`` schema (``closed-loop-v3/results/1``), every number at full precision: ``mode``;
``data``; ``hashes``; ``seeds`` (the kind of key and the labels, not the values); ``design``;
``tuned`` (v0.2's values, read from ``anchors.json``); ``truth``; ``units`` (per condition and
role); ``anchors`` (full run: v0.2's source, the tolerance, one row per anchor with v0.3's value,
v0.2's, the difference and whether they match, and the flag ``mismatch``); ``open_loop_check``;
``conditions.<nominal|shifted>`` (``eval_units``, ``estimator``, ``methods``,
``cells.<arm>.<loop>``, ``gap_b.<arm>``, and for nominal ``gamma_variants``,
``decomposition``); ``blocks``; ``claims`` (claim, row, condition, primary or not, level, label or
``null``, ``anchor_mismatch``, the intervals the rule reads); and, for a full run, ``runs``.
Infinite numbers are the strings ``"inf"`` and ``"-inf"``; a missing number is ``null``.
At the pointers of ``anchors.json`` the layout is v0.2's, for V1, V2L and V3L.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import platform
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from closed_loop.audit.guard import (  # noqa: E402
    COMMIT_LIMIT_PCT,
    GuardError,
    HeavyRunLock,
    commit_charge_percent,
    require_headroom,
)
from closed_loop.audit.ledger import Ledger, LedgerError  # noqa: E402
from closed_loop.audit.prereg import code_sha256, file_sha256  # noqa: E402
from closed_loop.stats.confseq import SPREAD_KURTOSIS_DIVISOR, SPREAD_MIN_PAIRS  # noqa: E402
from closed_loop_v2.conformal import (  # noqa: E402
    CalibPairs,
    SplitConformal,
    fit_v1,
    make_v2l,
    make_v3l,
)
from closed_loop_v2.data import DataError, HeldoutError, development_units  # noqa: E402
from closed_loop_v2.estimator import Estimator, EstimatorParams  # noqa: E402
from closed_loop_v2.metrics import (  # noqa: E402
    LifeMetrics,
    UnitTable,
    gap_b,
    life_metrics,
    policy_outcomes,
)
from closed_loop_v2.policy import BoundRule  # noqa: E402
from closed_loop_v2.replay import orders, replay, replay_static  # noqa: E402
from closed_loop_v2.stats import BET_TRUNCATION  # noqa: E402
from closed_loop_v2.types import N_SENSORS, SUBSETS, Trajectory  # noqa: E402

from closed_loop_v3 import anchors as anchors_mod  # noqa: E402
from closed_loop_v3 import report  # noqa: E402
from closed_loop_v3.anchors import AnchorsError  # noqa: E402
from closed_loop_v3.audit import bind_manifest, heavy_run  # noqa: E402
from closed_loop_v3.blocks import N_BLOCKS, run_blocks  # noqa: E402
from closed_loop_v3.gate import HASH_KEYS, HeldoutAccess3, current_hashes  # noqa: E402
from closed_loop_v3.methods import make_vo, make_vp, make_vr, probe_set  # noqa: E402
from closed_loop_v3.observation import Method3, V2Adapter  # noqa: E402
from closed_loop_v3.replay import replay3  # noqa: E402
from closed_loop_v3.seeds import V2_LABELS, V3_LABELS, Seeds  # noqa: E402
from closed_loop_v3.stats import Interval, mean_interval, paired_interval  # noqa: E402
from closed_loop_v3.verdicts import (  # noqa: E402
    ANCHOR_TOL,
    BAND,
    CAUSE_MARGIN,
    N_PRIMARY,
    PRIMARY_ALPHA,
    SECONDARY_ALPHA,
    verdict_of_claim,
)

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_REFUSED, EXIT_NOT_RUN = 0, 1, 2, 3, 4
OWNER = "closed-loop-v3"
SHIFT_FIT: tuple[str, ...] = ("FD001", "FD002")  # single fault mode: fit and calibrate here
SHIFT_EVAL: tuple[str, ...] = ("FD003", "FD004")  # two fault modes: evaluate here
QUICK_FIT_BELOW = 0.5
QUICK_CALIB_BELOW = 0.75
ARMS: tuple[str, ...] = ("V1", "V2L", "V3L", "VO", "VR", "VP")
VARIANT_ARMS: tuple[str, ...] = ("V2L", "VO", "VR")
CONDITIONS: tuple[str, ...] = ("nominal", "shifted")
# --freeze refuses a pre-registration that still carries any of these (as v0.2)
PREREG_PLACEHOLDERS: tuple[str, ...] = ("[T]", "[R]", "DRAFT", "Placeholders:")
INT_FIELDS = {f.name for f in fields(EstimatorParams) if f.type in ("int", int)}


@dataclass(frozen=True)
class Design:
    """The numbers the pre-registration fixes; ``--registered-table`` prints them for it.

    ``k``, ``r``, ``stratum_m``, ``alpha``, ``gamma``, ``aci_window`` and ``n_folds`` are v0.2's and
    must equal the design stored in ``anchors.json`` (``design_problems``); ``stratum_m`` here is
    only the fallback, a run takes ``M`` from the anchors (``run_design``).
    """

    k: int = 20  # engines running at once
    r: int = 20  # registered random orders per loop
    stratum_m: float = 35.0  # decision stratum (rows with m <= M cycles)
    alpha: float = 0.10  # two-sided level; 0.05 on each side
    gamma: float = 0.02  # ACI step
    aci_window: int = 500  # ACI rolling pool
    n_folds: int = 5  # unit-grouped cross-fitting folds of the scale model
    epsilon: float = 0.05  # probability that a life is a probe (VP)
    n_blocks: int = N_BLOCKS  # disjoint blocks of evaluation units
    gamma_variants: tuple[float, ...] = (0.005, 0.08)  # step sizes of the secondary rows


DESIGN = Design()
SHARED_WITH_V2: tuple[str, ...] = (
    "k",
    "r",
    "stratum_m",
    "alpha",
    "gamma",
    "aci_window",
    "n_folds",
)


# ----------------------------------------------------------------------------- paths


@dataclass(frozen=True)
class Paths:
    """Where everything lives, relative to a repository root."""

    root: Path

    @property
    def prereg(self) -> Path:
        return self.root / "docs" / "PREREGISTRATION.md"

    @property
    def anchors(self) -> Path:
        return self.root / "benchmarks" / "anchors.json"

    @property
    def manifest(self) -> Path:
        return self.root / "data" / "MANIFEST.json"

    @property
    def ledger(self) -> Path:
        return self.root / "benchmarks" / "ledger.jsonl"

    @property
    def results_json(self) -> Path:
        return self.root / "benchmarks" / "results.json"

    @property
    def results_md(self) -> Path:
        return self.root / "benchmarks" / "RESULTS.md"

    @property
    def readme(self) -> Path:
        return self.root / "README.md"

    @property
    def cache(self) -> Path:
        return self.root / "benchmarks" / ".cache"

    @property
    def unpublished(self) -> Path:
        return self.cache / "full-unpublished.json"

    @property
    def runs(self) -> Path:
        return self.root / "benchmarks" / "runs"

    @property
    def code_roots(self) -> tuple[Path, Path]:
        return (self.root / "closed_loop_v3", self.root / "benchmarks" / "run.py")


def hashes_now(paths: Paths) -> dict[str, str | None]:
    """The four hashes a freeze records, as the files are now (``None`` for a missing file)."""
    return current_hashes(paths.prereg, paths.anchors, paths.code_roots, paths.manifest)


# ----------------------------------------------------------------------------- tuned values


@dataclass(frozen=True)
class Tuned:
    """v0.2's tuned values, as ``anchors.json`` stores them (v0.3 tunes nothing)."""

    params: EstimatorParams
    h: float
    stratum_m: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": "anchors.json",
            "h": self.h,
            "stratum_m": self.stratum_m,
            "estimator": {f.name: getattr(self.params, f.name) for f in fields(EstimatorParams)},
        }


class TunedError(ValueError):
    """``anchors.json`` does not hold a usable set of tuned values."""


def tuned_of(doc: Mapping[str, Any]) -> Tuned:
    """The tuned values of an anchors document; ``TunedError`` if one is missing or invalid."""
    t = doc.get("tuned")
    if not isinstance(t, dict) or not isinstance(t.get("estimator"), dict):
        raise TunedError("anchors.json: 'tuned' needs an 'estimator' object")
    est = t["estimator"]
    names = [f.name for f in fields(EstimatorParams)]
    if sorted(est) != sorted(names):
        raise TunedError(f"anchors.json: tuned.estimator must have exactly {sorted(names)}")
    values: dict[str, Any] = {}
    for name in names:
        v = est[name]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TunedError(f"anchors.json: estimator {name} must be a number")
        if name in INT_FIELDS and not (isinstance(v, int) or float(v).is_integer()):
            raise TunedError(f"anchors.json: estimator {name} must be a whole number")
        values[name] = int(v) if name in INT_FIELDS else float(v)
    for key in ("h", "stratum_m"):
        v = t.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0:
            raise TunedError(f"anchors.json: tuned.{key} must be a positive number")
    try:
        params = EstimatorParams(**values)
    except ValueError as exc:
        raise TunedError(f"anchors.json: {exc}") from exc
    return Tuned(params, float(t["h"]), float(t["stratum_m"]))


def run_design(tuned: Tuned) -> Design:
    """The design a run uses: ``DESIGN`` with the tuned ``M``."""
    return replace(DESIGN, stratum_m=tuned.stratum_m)


def design_problems(design: Design, doc: Mapping[str, Any]) -> list[str]:
    """Where ``design`` disagrees with the design v0.2 froze, stored in the anchors."""
    stored = doc.get("design", {})
    out = []
    for name in SHARED_WITH_V2:
        if name not in stored:
            out.append(f"anchors.json has no design constant {name}")
        elif stored[name] != getattr(design, name):
            out.append(f"DESIGN.{name} is {getattr(design, name)!r}, v0.2 froze {stored[name]!r}")
    return out


# ----------------------------------------------------------------------------- registered values


def _exact(value: object) -> str:
    """A number as the registered table prints it: ``repr``, the shortest exact round trip."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"not a number: {value!r}")
    return repr(value)


def registered_table(design: Design, tuned: Tuned, doc: Mapping[str, Any]) -> str:
    """The registered-values table the pre-registration must contain verbatim (no final newline).

    One row per value: the design constants, ``M`` and ``h`` and every estimator parameter from the
    anchors (v0.2's), the verdict constants and levels, the interval rule's constants (the t guard's
    two from v0.1, the betting truncation from v0.2) and the key of v0.2's seeds. Numbers are
    printed with ``repr``, so nothing is rounded. ``design.stratum_m`` is not printed: ``M`` is
    the tuned value.
    """
    in_run = "`DESIGN` in `benchmarks/run.py`"
    in_anchors = "`benchmarks/anchors.json`"
    in_verdicts = "`closed_loop_v3/verdicts.py`"
    in_v2_stats = "`closed_loop_v2.stats` (v0.2)"
    in_v01 = "`closed_loop.stats.confseq` (v0.1)"
    rows: list[tuple[str, str, str]] = [
        ("k", _exact(design.k), in_run),
        ("r", _exact(design.r), in_run),
        ("stratum_m", _exact(tuned.stratum_m), in_anchors),
        ("alpha", _exact(design.alpha), in_run),
        ("gamma", _exact(design.gamma), in_run),
        ("aci_window", _exact(design.aci_window), in_run),
        ("n_folds", _exact(design.n_folds), in_run),
        ("epsilon", _exact(design.epsilon), in_run),
        ("n_blocks", _exact(design.n_blocks), in_run),
    ]
    rows += [(f"gamma_variant.{i}", _exact(g), in_run) for i, g in enumerate(design.gamma_variants)]
    rows.append(("h", _exact(tuned.h), in_anchors))
    rows += [
        (f"estimator.{f.name}", _exact(getattr(tuned.params, f.name)), in_anchors)
        for f in fields(EstimatorParams)
    ]
    rows += [
        ("BAND", _exact(BAND), in_verdicts),
        ("CAUSE_MARGIN", _exact(CAUSE_MARGIN), in_verdicts),
        ("N_PRIMARY", _exact(N_PRIMARY), in_verdicts),
        ("PRIMARY_ALPHA", _exact(PRIMARY_ALPHA), in_verdicts),
        ("SECONDARY_ALPHA", _exact(SECONDARY_ALPHA), in_verdicts),
        ("ANCHOR_TOL", _exact(ANCHOR_TOL), in_verdicts),
        ("SPREAD_MIN_PAIRS", _exact(SPREAD_MIN_PAIRS), in_v01),
        ("SPREAD_KURTOSIS_DIVISOR", _exact(SPREAD_KURTOSIS_DIVISOR), in_v01),
        ("BET_TRUNCATION", _exact(BET_TRUNCATION), in_v2_stats),
        ("v2_prereg_sha256", f"`{doc['source']['prereg_sha256']}`", in_anchors),
    ]
    lines = ["| Value | Registered | From |", "|---|---|---|"]
    lines += [f"| `{name}` | {value} | {source} |" for name, value, source in rows]
    return "\n".join(lines)


def _normalised(text: str) -> str:
    """LF line ends and no trailing spaces, as ``prereg_sha256`` normalises before hashing."""
    return "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").split("\n"))


def has_table(text: str, table: str) -> bool:
    """True if ``text`` contains ``table`` verbatim, after the hash's line normalisation."""
    return _normalised(table) in _normalised(text)


def load_run_inputs(paths: Paths) -> tuple[dict[str, Any], Tuned, Design]:
    """``anchors.json``, its tuned values and the design a run uses.

    ``AnchorsError`` or ``TunedError`` if the file is missing, malformed or holds a bad value.
    """
    doc = anchors_mod.load_anchors(paths.anchors)
    tuned = tuned_of(doc)
    return doc, tuned, run_design(tuned)


def anchors_file_problems(paths: Paths, doc: Mapping[str, Any]) -> list[str]:
    """Why ``anchors.json`` cannot be frozen or used: its own checks, and ``DESIGN`` against it."""
    manifest = file_sha256(paths.manifest) if paths.manifest.is_file() else None
    return [*anchors_mod.anchors_problems(doc, manifest), *design_problems(DESIGN, doc)]


def registered_table_problem(paths: Paths) -> str | None:
    """Why the pre-registration does not hold the table the code would register now, or None.

    Run at ``--full`` before any held-out read and at ``--check``: after the freeze the document
    and ``anchors.json`` are fixed by their hashes, so a mismatch here means that a registered
    value in the code (``DESIGN``, ``verdicts.py``) or in the installed v0.1 or v0.2 has changed.
    """
    doc, tuned, design = load_run_inputs(paths)
    if not paths.prereg.is_file():
        return f"{paths.prereg.name} does not exist"
    table = registered_table(design, tuned, doc)
    if not has_table(paths.prereg.read_text(encoding="utf-8"), table):
        return (
            f"{paths.prereg.name} does not hold the registered-values table the code gives now "
            "(run --registered-table to see it)"
        )
    return None


def prereg_problems(text: str, table: str | None) -> list[str]:
    """Why the pre-registration ``text`` cannot be frozen against the registered ``table``."""
    body = _normalised(text)
    problems = [f"it still contains {p!r}" for p in PREREG_PLACEHOLDERS if p in body]
    if table is not None and not has_table(text, table):
        problems.append(
            "it does not contain the registered-values table verbatim "
            "(the table follows; paste it into the document)"
        )
    return problems


# ----------------------------------------------------------------------------- units


def _draw(text: str) -> float:
    digest = hashlib.sha256(text.encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def quick_role(subset: str, unit: int) -> str:
    """``fit``, ``calib`` or ``eval`` for a dev unit in ``--quick`` (v0.2's re-split, same hash)."""
    u = _draw(f"closed-loop-v2/quick/{subset}/{unit}")
    return "fit" if u < QUICK_FIT_BELOW else "calib" if u < QUICK_CALIB_BELOW else "eval"


@dataclass(frozen=True)
class DevSets:
    """What a run may read before any held-out data: fit and calibration units per condition."""

    fit: dict[str, list[Trajectory]]
    calib: dict[str, list[Trajectory]]


def truth_cap(tuned: Tuned) -> int:
    """The cap on the truth: the estimator's ``cap``, a whole number of cycles. Every trajectory a
    run reads is capped at it (v0.2's ADR 0001, amendment of 10 November 2026)."""
    cap = float(tuned.params.cap)
    if not cap.is_integer():
        raise TunedError(f"estimator cap must be a whole number of cycles, got {cap!r}")
    return int(cap)


def _in(trajs: Sequence[Trajectory], subsets: Sequence[str]) -> list[Trajectory]:
    return [t for t in trajs if t.subset in subsets]


def quick_sets() -> tuple[DevSets, Callable[[], list[Trajectory]]]:
    """``--quick``: dev units only, re-split by v0.2's quick hash."""
    dev = development_units("dev")
    split: dict[str, list[Trajectory]] = {"fit": [], "calib": [], "eval": []}
    for t in dev:
        split[quick_role(t.subset, t.unit)].append(t)
    sets = DevSets(
        fit={"nominal": split["fit"], "shifted": _in(split["fit"], SHIFT_FIT)},
        calib={"nominal": split["calib"], "shifted": _in(split["calib"], SHIFT_FIT)},
    )
    return sets, lambda: split["eval"]


def full_sets(access: HeldoutAccess3) -> tuple[DevSets, Callable[[], list[Trajectory]]]:
    """``--full``: dev and calib units now; eval units only when asked for."""
    dev = development_units("dev")
    calib = development_units("calib")
    sets = DevSets(
        fit={"nominal": dev, "shifted": _in(dev, SHIFT_FIT)},
        calib={"nominal": calib, "shifted": _in(calib, SHIFT_FIT)},
    )
    return sets, access.eval_units


def _counts(trajs: Sequence[Trajectory]) -> dict[str, Any]:
    by = {s: sum(t.subset == s for t in trajs) for s in SUBSETS}
    return {"total": len(trajs), "by_subset": {s: n for s, n in by.items() if n}}


def unit_key(t: Trajectory) -> str:
    return f"{t.subset}/{t.unit}"


def check_unit_order(trajs: Sequence[Trajectory]) -> None:
    """The units must be in unit-key order (subset in file order, then unit number): the betting
    interval reads the per-unit values in this order before the seeded permutation."""
    keys = [(SUBSETS.index(t.subset), t.unit) for t in trajs]
    if keys != sorted(keys):
        raise ValueError("evaluation units must be in unit-key order (subset, then unit number)")


# ----------------------------------------------------------------------------- the pipeline


Log = Callable[[str], None]


class Stages:
    """Wall-clock time per stage, logged as each stage ends and kept for a summary."""

    def __init__(self, log: Log) -> None:
        self._log = log
        self.seconds: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            self.seconds[name] = self.seconds.get(name, 0.0) + dt
            self._log(f"stage {name}: {dt:.1f} s")

    def summary(self) -> list[str]:
        return [f"{name}: {sec:.1f} s" for name, sec in self.seconds.items()]


@dataclass
class Fitted:
    """One condition after fitting and calibration, before any evaluation unit is read."""

    estimator: Estimator
    calib: CalibPairs
    v1: SplitConformal


def require_cap(units: Sequence[Trajectory], cap: int, what: str) -> None:
    """Refuse trajectories whose truth is not capped at ``cap`` (v0.2's ``require_cap``)."""
    wrong = sorted({str(t.rul_cap) for t in units if t.rul_cap != cap})
    if wrong:
        raise ValueError(f"{what}: trajectories capped at {', '.join(wrong)}, not at {cap}")


def fit_condition(
    cond: str, sets: DevSets, tuned: Tuned, design: Design, seeds: Seeds, log: Log
) -> Fitted:
    """Fit the estimator and calibrate V1, exactly as v0.2's ``fit_condition`` (v0.2's seeds)."""
    t0 = time.perf_counter()
    fit_units, calib_units = sets.fit[cond], sets.calib[cond]
    require_cap(calib_units, truth_cap(tuned), f"{cond} calibration")
    est = Estimator.fit(
        fit_units, tuned.params, seed=seeds.v2(f"fit-{cond}"), n_folds=design.n_folds
    )
    calib = [(t, est.predict(t)) for t in calib_units]
    v1 = fit_v1(calib, alpha=design.alpha, seed=seeds.v2("calib-draw"))
    log(
        f"{cond}: fitted on {len(fit_units)} units, calibrated on {len(calib_units)} "
        f"({time.perf_counter() - t0:.1f} s)"
    )
    return Fitted(est, calib, v1)


def _iv(x: Interval) -> dict[str, Any]:
    return x.to_dict()


def _list(a: NDArray[np.float64]) -> list[float | None]:
    return [None if not np.isfinite(v) else float(v) for v in a]


def _qpair(q: Any) -> list[float]:
    return [float(q.q_lo), float(q.q_hi)]


def _alpha_t(method: Method3) -> float:
    """``alpha_t`` of an arm, looking through ``V2Adapter`` to the v0.2 method it wraps."""
    inner: Any = getattr(method, "method", method)
    return float(inner.alpha_t)


@dataclass
class ArmRuns:
    """One arm in one loop: a ``LifeMetrics`` per order, the final ``alpha_t`` of each order and
    (for the checks) each order's ``ReplayRun``."""

    metrics: list[LifeMetrics]
    finals: list[float]
    runs: list[Any]


def run_arm(
    lives: Sequence[tuple[Trajectory, Any]],
    make: Callable[[], Method3],
    rule: BoundRule | None,
    perms: NDArray[np.intp],
    design: Design,
    *,
    probes: Callable[[int], frozenset[int]] | None = None,
    keep_runs: bool = False,
) -> ArmRuns:
    """Replay one arm over every order with a fresh method per order (pool from V1's draw)."""
    out = ArmRuns([], [], [])
    for j in range(perms.shape[0]):
        method = make()
        run = replay3(
            lives,
            method,
            rule,
            k=design.k,
            order=perms[j],
            probes=probes(j) if probes is not None else (),
        )
        out.metrics.append(life_metrics(lives, run, stratum_m=design.stratum_m))
        out.finals.append(_alpha_t(method))
        if keep_runs:
            out.runs.append(run)
    return out


def _assert_equal_v2_replay(
    name: str,
    loop: str,
    lives: Sequence[tuple[Trajectory, Any]],
    got: ArmRuns,
    make_v2: Callable[[], Any],
    rule: BoundRule | None,
    perms: NDArray[np.intp],
    design: Design,
) -> None:
    """``replay3`` through ``V2Adapter`` against v0.2's own ``replay``: every life, the order in
    which lives were resolved, the step count and the quantile changes, in every order."""
    for j in range(perms.shape[0]):
        method = make_v2()
        ref = replay(lives, method, rule, k=design.k, order=perms[j])
        new = got.runs[j]
        same = (
            ref.same_lives(new)
            and ref.resolved == new.resolved
            and ref.n_steps == new.n_steps
            and ref.quantile_changes == new.quantile_changes
            and float(method.alpha_t) == got.finals[j]
        )
        if not same:
            raise RuntimeError(f"replay3 differs from v0.2's replay for {name}, {loop}, order {j}")


def _v2_factory(arm: str, calib: CalibPairs, kw: Mapping[str, Any]) -> Callable[[], Any]:
    """A fresh v0.2 method (V2L or V3L) with the arm's arguments, for the equality check."""
    make = make_v2l if arm == "V2L" else make_v3l
    return lambda: make(calib, **kw)


def _same_open_run(a: ArmRuns, b: ArmRuns) -> bool:
    """Two arms' open-loop replays are equal: every life, every order, and the final alpha_t."""
    return (
        len(a.runs) == len(b.runs)
        and a.finals == b.finals
        and all(
            x.same_lives(y) and x.resolved == y.resolved
            for x, y in zip(a.runs, b.runs, strict=True)
        )
    )


def evaluate_condition(
    cond: str,
    fitted: Fitted,
    eval_units: Sequence[Trajectory],
    tuned: Tuned,
    design: Design,
    seeds: Seeds,
    stages: Stages,
    log: Log,
    *,
    primary: bool,
    check_v2: bool,
) -> tuple[dict[str, Any], UnitTable, dict[str, Any]]:
    """Replay every arm in both loops on ``eval_units`` and summarise one condition.

    ``primary`` (the nominal condition) adds the step-size variants, the decomposition and the
    open-loop equality check of V2L, VO and VR; ``check_v2`` (``--quick``) asserts that ``replay3``
    equals v0.2's ``replay`` for V2L and V3L. Returns the condition's dict, its ``UnitTable`` and
    the extras the claims need.
    """
    t0 = time.perf_counter()
    require_cap(eval_units, truth_cap(tuned), f"{cond} evaluation")
    check_unit_order(eval_units)
    interval_seed = seeds.v3("interval-order")
    probe_seed = seeds.v3("probes")
    calib_seed = seeds.v2("calib-draw")
    with stages.stage(f"{cond}: predict"):
        lives = [(t, fitted.estimator.predict(t)) for t in eval_units]
    rule = BoundRule(tuned.h)
    loops: tuple[tuple[str, BoundRule | None], ...] = (("open", None), ("closed", rule))
    perms = orders(len(lives), design.r, seeds.v2("orders"))
    n = len(lives)

    def common(gamma: float) -> dict[str, Any]:
        return {
            "seed": calib_seed,
            "alpha": design.alpha,
            "gamma": gamma,
            "window": design.aci_window,
        }

    def adaptive(arm: str, gamma: float) -> Callable[[], Method3]:
        kw = common(gamma)
        if arm == "V2L":
            return lambda: V2Adapter(make_v2l(fitted.calib, **kw))
        if arm == "V3L":
            return lambda: V2Adapter(make_v3l(fitted.calib, **kw))
        if arm == "VO":
            return lambda: make_vo(fitted.calib, **kw)
        if arm == "VR":
            return lambda: make_vr(fitted.calib, **kw)
        return lambda: make_vp(fitted.calib, **kw)

    probe_sets = [probe_set(probe_seed, j, n, design.epsilon) for j in range(design.r)]

    def probes_of(j: int) -> frozenset[int]:
        return probe_sets[j]

    runs: dict[tuple[str, str], list[LifeMetrics]] = {}
    finals: dict[str, dict[str, list[float]]] = {a: {} for a in ARMS if a != "V1"}
    open_check: dict[str, Any] | None = None
    with stages.stage(f"{cond}: V1"):
        for loop, rl in loops:
            runs[("V1", loop)] = [
                life_metrics(
                    lives,
                    replay_static(lives, fitted.v1.quantiles(), rl),
                    stratum_m=design.stratum_m,
                )
            ]
    for arm in ("V2L", "V3L"):
        with stages.stage(f"{cond}: {arm}"):
            made = {}
            for loop, rl in loops:
                # the runs are kept for the equality checks only (they are large)
                keep = check_v2 or (arm == "V2L" and loop == "open")
                got = run_arm(lives, adaptive(arm, design.gamma), rl, perms, design, keep_runs=keep)
                runs[(arm, loop)], finals[arm][loop] = got.metrics, got.finals
                made[loop] = got
                if check_v2:
                    make_v2 = _v2_factory(arm, fitted.calib, common(design.gamma))
                    _assert_equal_v2_replay(arm, loop, lives, got, make_v2, rl, perms, design)
            if arm == "V2L":
                v2l_open = made["open"]
    with stages.stage(f"{cond}: VO, VR"):
        # the open loop of V2L, VO and VR is one method (every label is exact): computed once, with
        # an equality check of the other two against it, order by order
        for arm in ("VO", "VR"):
            runs[(arm, "open")] = runs[("V2L", "open")]
            finals[arm]["open"] = finals["V2L"]["open"]
            got = run_arm(lives, adaptive(arm, design.gamma), None, perms, design, keep_runs=True)
            if not _same_open_run(got, v2l_open):
                raise RuntimeError(f"{arm} differs from V2L in the open loop, where they are one")
            got = run_arm(lives, adaptive(arm, design.gamma), rule, perms, design)
            runs[(arm, "closed")], finals[arm]["closed"] = got.metrics, got.finals
        open_check = {"orders": design.r, "arms": ["VO", "VR"], "equal_to": "V2L", "equal": True}
    with stages.stage(f"{cond}: VP"):
        for loop, rl in loops:
            got = run_arm(lives, adaptive("VP", design.gamma), rl, perms, design, probes=probes_of)
            runs[("VP", loop)], finals["VP"][loop] = got.metrics, got.finals
    variants: dict[str, Any] = {}
    if primary:
        with stages.stage(f"{cond}: step-size variants"):
            for step in design.gamma_variants:
                entry: dict[str, ArmRuns] = {}
                for arm in VARIANT_ARMS:
                    entry[arm] = run_arm(lives, adaptive(arm, step), rule, perms, design)
                open_run = run_arm(lives, adaptive("V2L", step), None, perms, design)
                variants[report.gamma_key(step)] = {"closed": entry, "open": open_run}
    table = UnitTable([unit_key(t) for t in eval_units])
    cells: dict[str, dict[str, Any]] = {}
    a = SECONDARY_ALPHA
    for arm in ARMS:
        cells[arm] = {}
        for loop, _ in loops:
            cov = table.add(arm, loop, runs[(arm, loop)])
            ins = cov.in_stratum
            cells[arm][loop] = {
                "orders": cov.n_orders,
                "coverage_lo": _iv(
                    mean_interval(cov.cover_lo, lo=0.0, hi=1.0, alpha=a, seed=interval_seed)
                ),
                "stratum_coverage_lo": _iv(
                    mean_interval(
                        cov.stratum_cover_lo[ins], lo=0.0, hi=1.0, alpha=a, seed=interval_seed
                    )
                ),
                "stratum_units": int(ins.sum()),
                "stratum_excluded": cov.stratum_excluded,
                "policy": asdict(policy_outcomes(runs[(arm, loop)])),
                "per_unit": {
                    "cover_lo": _list(cov.cover_lo),
                    "stratum_cover_lo": _list(cov.stratum_cover_lo),
                },
            }
    gaps: dict[str, Any] = {}
    for arm in ARMS:
        g = gap_b(table, arm)
        gaps[arm] = {
            "pooled": _iv(
                paired_interval(
                    g.pooled_closed, g.pooled_open, lo=0.0, hi=1.0, alpha=a, seed=interval_seed
                )
            ),
            "stratum": _iv(
                paired_interval(
                    g.stratum_closed, g.stratum_open, lo=0.0, hi=1.0, alpha=a, seed=interval_seed
                )
            ),
            "stratum_units": int(g.stratum_units.size),
            "stratum_dropped": g.stratum_dropped,
        }
    gamma_out: dict[str, Any] = {}
    for gkey, parts in variants.items():
        gamma_out[gkey] = {}
        open_run = parts["open"]
        open_cov = UnitTable([unit_key(t) for t in eval_units])
        open_cell = open_cov.add("V2L", "open", open_run.metrics)
        for arm, got in parts["closed"].items():
            tab = UnitTable([unit_key(t) for t in eval_units])
            closed_cell = tab.add(arm, "closed", got.metrics)
            tab.add(arm, "open", open_run.metrics)
            g = gap_b(tab, arm)
            gamma_out[gkey][arm] = {
                "gap_b": {
                    "pooled": _iv(
                        paired_interval(
                            g.pooled_closed,
                            g.pooled_open,
                            lo=0.0,
                            hi=1.0,
                            alpha=a,
                            seed=interval_seed,
                        )
                    ),
                    "stratum": _iv(
                        paired_interval(
                            g.stratum_closed,
                            g.stratum_open,
                            lo=0.0,
                            hi=1.0,
                            alpha=a,
                            seed=interval_seed,
                        )
                    ),
                    "stratum_units": int(g.stratum_units.size),
                    "stratum_dropped": g.stratum_dropped,
                },
                "coverage_lo": {
                    "closed": _iv(
                        mean_interval(
                            closed_cell.cover_lo, lo=0.0, hi=1.0, alpha=a, seed=interval_seed
                        )
                    ),
                    "open": _iv(
                        mean_interval(
                            open_cell.cover_lo, lo=0.0, hi=1.0, alpha=a, seed=interval_seed
                        )
                    ),
                },
                "final_alpha_t": {"closed": got.finals, "open": open_run.finals},
            }
    extra: dict[str, Any] = {}
    decomposition = None
    if primary:
        vo_closed, v2l_closed = table[("VO", "closed")], table[("V2L", "closed")]
        censoring = paired_interval(
            v2l_closed.cover_lo, vo_closed.cover_lo, lo=0.0, hi=1.0, alpha=a, seed=interval_seed
        )
        total, selection = gaps["V2L"]["pooled"], gaps["VO"]["pooled"]
        decomposition = {
            "censoring": _iv(censoring),
            "selection": selection,
            "total": total,
            "identity_error": abs(
                float(total["estimate"])
                - float(censoring.estimate or 0.0)
                - float(selection["estimate"])
            ),
        }
    cm = fitted.estimator.condition_model
    methods: dict[str, Any] = {
        "V1": {
            "kind": "split",
            "quantiles": _qpair(fitted.v1.quantiles()),
            "order_independent": True,
        }
    }
    rule_names = {
        "V2L": "naive",
        "V3L": "skip",
        "VO": "oracle",
        "VR": "redistribute",
        "VP": "probe",
    }
    for arm, rname in rule_names.items():
        methods[arm] = {
            "kind": "adaptive",
            "rule": rname,
            "initial_quantiles": _qpair(fitted.v1.quantiles()),
            "final_alpha_t": finals[arm],
            "order_independent": False,
        }
    methods["VP"]["probe_fraction"] = float(np.mean([len(p) / n for p in probe_sets])) if n else 0.0
    out: dict[str, Any] = {
        "eval_units": list(table.units),
        "estimator": {
            "seed_label": f"fit-{cond}",
            "kept_sensors": [int(i) + 1 for i in cm.kept],
            "dropped_sensors": [i + 1 for i in range(N_SENSORS) if i not in cm.kept],
        },
        "stratum_rows": int(sum(int((p.m <= design.stratum_m).sum()) for _, p in lives)),
        "rows": int(sum(t.n for t in eval_units)),
        "methods": methods,
        "cells": cells,
        "gap_b": gaps,
    }
    if primary:
        out["gamma_variants"] = gamma_out
        out["decomposition"] = decomposition
    extra["open_loop_check"] = open_check
    extra["lives"] = lives
    log(f"{cond}: replayed {len(lives)} lives ({time.perf_counter() - t0:.1f} s)")
    return out, table, extra


def _claim(
    name: str,
    row: str,
    cond: str,
    primary: bool,
    intervals: Mapping[str, Interval | Mapping[str, Any]],
    *,
    anchor_mismatch: bool = False,
) -> dict[str, Any]:
    """One claim row. A primary row takes its label from ``verdict_of_claim`` (the one place the
    rules and the anchor rule are applied); a secondary row has none."""
    claim: dict[str, Any] = {
        "claim": name,
        "row": row,
        "condition": cond,
        "primary": primary,
        "alpha": PRIMARY_ALPHA if primary else SECONDARY_ALPHA,
        "verdict": None,
        "anchor_mismatch": anchor_mismatch,
        "intervals": {
            k: v if isinstance(v, Mapping) else v.to_dict() for k, v in intervals.items()
        },
    }
    if primary:
        claim["verdict"] = verdict_of_claim(claim)
    return claim


def build_claims(
    nominal: UnitTable,
    shifted: UnitTable,
    conditions: Mapping[str, Any],
    blocks: Mapping[str, Any],
    design: Design,
    *,
    interval_seed: int,
    anchor_mismatch: bool,
) -> list[dict[str, Any]]:
    """Every claim row of ADR 0001 section 5: five primary verdicts and the secondary intervals.

    The primary rows are judged at ``PRIMARY_ALPHA``; ``anchor_mismatch`` (a full run whose anchors
    are out of tolerance) turns every primary label to inconclusive and is recorded on each row.
    """
    claims: list[dict[str, Any]] = []
    p = PRIMARY_ALPHA

    def gap_pair(arm: str, alpha: float) -> tuple[Interval, Interval]:
        g = gap_b(nominal, arm)
        kw: dict[str, Any] = {"lo": 0.0, "hi": 1.0, "alpha": alpha, "seed": interval_seed}
        return (
            paired_interval(g.pooled_closed, g.pooled_open, **kw),
            paired_interval(g.stratum_closed, g.stratum_open, **kw),
        )

    for name, arm in (("C3-ORACLE", "VO"), ("C3-CAUSE", None), ("C3-RTR", "VR")):
        if arm is None:
            diff = paired_interval(
                nominal[("VO", "closed")].cover_lo,
                nominal[("V2L", "closed")].cover_lo,
                lo=0.0,
                hi=1.0,
                alpha=p,
                seed=interval_seed,
            )
            claims.append(
                _claim(
                    name,
                    "pooled",
                    "nominal",
                    True,
                    {"diff": diff},
                    anchor_mismatch=anchor_mismatch,
                )
            )
            continue
        pooled, stratum = gap_pair(arm, p)
        for row, iv in (("pooled", pooled), ("stratum", stratum)):
            claims.append(
                _claim(name, row, "nominal", True, {"gap": iv}, anchor_mismatch=anchor_mismatch)
            )
    nominal_c = conditions["nominal"]
    # replication rows: v0.2's arms, a second read of numbers v0.2 published
    for arm in ("V1", "V2L", "V3L"):
        for row in ("pooled", "stratum"):
            g = nominal_c["gap_b"][arm][row]
            claims.append(
                _claim("C3-REPLICATE", f"Gap_B({arm}), {row}", "nominal", False, {"gap": g})
            )
    for row in ("pooled", "stratum"):
        g = nominal_c["gap_b"]["VP"][row]
        claims.append(_claim("C3-VP", f"Gap_B(VP), {row}", "nominal", False, {"gap": g}))
    for gamma in design.gamma_variants:
        entry = nominal_c["gamma_variants"][report.gamma_key(gamma)]
        for arm in VARIANT_ARMS:
            for row in ("pooled", "stratum"):
                claims.append(
                    _claim(
                        "C3-STEP",
                        f"Gap_B({arm}) at gamma {gamma:g}, {row}",
                        "nominal",
                        False,
                        {"gap": entry[arm]["gap_b"][row]},
                    )
                )
    dec = nominal_c["decomposition"]
    claims.append(
        _claim(
            "C3-DECOMP",
            "censoring: c(V2L, closed) minus c(VO, closed), pooled",
            "nominal",
            False,
            {"diff": dec["censoring"]},
        )
    )
    claims.append(
        _claim(
            "C3-DECOMP", "selection: Gap_B(VO), pooled", "nominal", False, {"gap": dec["selection"]}
        )
    )
    claims.append(
        _claim("C3-DECOMP", "total: Gap_B(V2L), pooled", "nominal", False, {"gap": dec["total"]})
    )
    s1 = shifted[("V1", "closed")].cover_lo
    for arm in ("V2L", "V3L", "VO", "VR", "VP"):
        iv = paired_interval(
            shifted[(arm, "closed")].cover_lo,
            s1,
            lo=0.0,
            hi=1.0,
            alpha=SECONDARY_ALPHA,
            seed=interval_seed,
        )
        claims.append(
            _claim("C3-SHIFT", f"{arm} minus V1, closed-loop c^lo", "shifted", False, {"diff": iv})
        )
    for arm, g in blocks["gap_b"].items():
        claims.append(
            _claim(
                "C3-BLOCKS",
                f"Gap_B({arm}), mean of {blocks['n_blocks']} block means",
                "nominal",
                False,
                {"gap": g},
            )
        )
    return claims


def design_dict(design: Design) -> dict[str, Any]:
    return {
        **asdict(design),
        "gamma_variants": list(design.gamma_variants),
        "primary_alpha": PRIMARY_ALPHA,
        "secondary_alpha": SECONDARY_ALPHA,
        "band": BAND,
        "cause_margin": CAUSE_MARGIN,
        "anchor_tol": ANCHOR_TOL,
        "shift_fit_subsets": list(SHIFT_FIT),
        "shift_eval_subsets": list(SHIFT_EVAL),
    }


def run_pipeline(
    sets: DevSets,
    heldout: Callable[[], list[Trajectory]],
    *,
    mode: str,
    seeds: Seeds,
    hashes: Mapping[str, str | None],
    anchors_doc: Mapping[str, Any],
    tuned: Tuned,
    design: Design,
    log: Log,
    headroom: Callable[[], object],
    stages: Stages | None = None,
    runs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit, calibrate, read the evaluation units, replay, summarise: the ``results.json`` dict.

    ``design.stratum_m`` must be ``tuned.stratum_m`` (build it with ``run_design``); ``ValueError``
    otherwise, before anything is fitted or read. A full run (``mode == "full"``) compares the
    anchors; a quick run does not and asserts ``replay3`` equals v0.2's ``replay``. ``runs`` (a
    full run only) is stored as ``results["runs"]``.
    """
    if design.stratum_m != tuned.stratum_m:
        raise ValueError(
            f"the design's M ({design.stratum_m!r}) is not the tuned M ({tuned.stratum_m!r}); "
            "build the design with run_design(tuned)"
        )
    stages = stages if stages is not None else Stages(log)
    quick = mode == "quick"
    cap = truth_cap(tuned)
    sets = DevSets(
        fit={c: [t.capped(cap) for t in v] for c, v in sets.fit.items()},
        calib={c: [t.capped(cap) for t in v] for c, v in sets.calib.items()},
    )
    fitted = {}
    for cond in CONDITIONS:
        with stages.stage(f"{cond}: fit"):
            fitted[cond] = fit_condition(cond, sets, tuned, design, seeds, log)
        headroom()
    with stages.stage("read evaluation units"):
        eval_units = [t.capped(cap) for t in heldout()]
    log(f"evaluation units: {len(eval_units)}")
    eval_sets = {"nominal": eval_units, "shifted": _in(eval_units, SHIFT_EVAL)}
    conditions: dict[str, Any] = {}
    tables: dict[str, UnitTable] = {}
    extras: dict[str, dict[str, Any]] = {}
    for cond in CONDITIONS:
        conditions[cond], tables[cond], extras[cond] = evaluate_condition(
            cond,
            fitted[cond],
            eval_sets[cond],
            tuned,
            design,
            seeds,
            stages,
            log,
            primary=cond == "nominal",
            check_v2=quick,
        )
        headroom()
    nominal_extra = extras["nominal"]
    with stages.stage("blocks"):
        blocks = run_blocks(
            nominal_extra["lives"],
            conditions["nominal"]["eval_units"],
            fitted["nominal"].calib,
            BoundRule(tuned.h),
            k=design.k,
            r=design.r,
            alpha=design.alpha,
            gamma=design.gamma,
            window=design.aci_window,
            stratum_m=design.stratum_m,
            calib_seed=seeds.v2("calib-draw"),
            orders_seed=seeds.v2("orders"),
            blocks_seed=seeds.v3("blocks"),
            n_blocks=design.n_blocks,
        )
    headroom()
    units: dict[str, dict[str, Any]] = {
        cond: {
            "fit": _counts(sets.fit[cond]),
            "calib": _counts(sets.calib[cond]),
            "eval": _counts(eval_sets[cond]),
        }
        for cond in CONDITIONS
    }
    results: dict[str, Any] = {
        "schema": report.SCHEMA,
        "mode": mode,
        "data": report.DATA_NOTE,
        "hashes": dict(hashes),
        "seeds": {
            "v2_key": "quick" if quick else "v2_prereg_sha256",
            "v3_key": "quick" if quick else "prereg_sha256",
            "v2_labels": list(V2_LABELS),
            "v3_labels": list(V3_LABELS),
        },
        "design": design_dict(design),
        "tuned": tuned.to_dict(),
        "truth": {"capped_at": cap, "definition": "min(remaining life, cap)"},
        "units": units,
        "conditions": conditions,
        "open_loop_check": {c: extras[c]["open_loop_check"] for c in CONDITIONS},
        "blocks": blocks,
    }
    if quick:
        results["anchors"] = {"compared": False}
        mismatch = False
    else:
        rows = anchors_mod.compare(results, anchors_doc)
        mismatch = anchors_mod.has_mismatch(rows)
        src = anchors_doc["source"]
        results["anchors"] = {
            "compared": True,
            "mismatch": mismatch,
            "tolerance": ANCHOR_TOL,
            "source": {k: src[k] for k in ("prereg_sha256", "results_sha256", "ledger_head")},
            "rows": [r.to_dict() for r in rows],
        }
    results["claims"] = build_claims(
        tables["nominal"],
        tables["shifted"],
        conditions,
        blocks,
        design,
        interval_seed=seeds.v3("interval-order"),
        anchor_mismatch=mismatch,
    )
    if runs is not None:
        results["runs"] = dict(runs)
    return results


# ----------------------------------------------------------------------------- outputs


def render_documents(text: str) -> tuple[dict[str, Any], str, str]:
    """``results.json`` text to its parsed form, ``RESULTS.md`` and the README block, linted.

    Both documents are rendered from the parsed JSON, exactly as ``--check`` renders them.
    ``ValueError`` if either would use an absolute.
    """
    parsed = json.loads(text)
    md = report.render_results_md(parsed)
    block = report.render_readme_block(parsed)
    data = report.data_strings(parsed)
    for name, body in (("RESULTS.md", md), ("the README block", block)):
        found = report.absolutes_in(body, data)
        if found:
            raise ValueError(f"{name} would contain the absolute {found[0]!r}")
    return parsed, md, block


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def peak_memory_mb() -> tuple[float, float] | None:
    """Peak working set and peak private commit of this process, in MB (Windows), else None."""
    if sys.platform != "win32":
        return None

    class _Counters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    windll: Any = getattr(ctypes, "windll", None)
    if windll is None:
        return None
    counters = _Counters()
    counters.cb = ctypes.sizeof(_Counters)
    handle = windll.kernel32.GetCurrentProcess()
    if not windll.kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
        return None
    mb = 1024.0 * 1024.0
    return counters.PeakWorkingSetSize / mb, counters.PeakPagefileUsage / mb


def library_versions() -> dict[str, str]:
    from importlib.metadata import version

    import closed_loop
    import closed_loop_v2

    v01 = Path(closed_loop.__file__).resolve().parent
    v02 = Path(closed_loop_v2.__file__).resolve().parent
    return {
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "scipy": version("scipy"),
        "scikit-learn": version("scikit-learn"),
        # v0.1 and v0.2 supply the ledger, the guard, the t guard, the data layer, the estimator and
        # V1, V2L and V3L; their code is outside this repository's code hash, so their versions and
        # hashes are kept
        "closed-loop": version("closed-loop"),
        "closed-loop code_sha256": code_sha256([v01]),
        "closed-loop-v2": version("closed-loop-v2"),
        "closed-loop-v2 code_sha256": code_sha256([v02]),
    }


LIBRARY_KEYS = (
    "closed-loop",
    "closed-loop code_sha256",
    "closed-loop-v2",
    "closed-loop-v2 code_sha256",
)


def library_changes(freeze: Mapping[str, Any], now: Mapping[str, str]) -> list[str]:
    """The v0.1 and v0.2 library keys whose value now is not the one the freeze recorded.

    Their code is outside this repository's code hash, so the freeze keeps their versions and
    hashes (``versions``); a freeze that kept none cannot be compared, and every key is listed.
    """
    recorded = freeze.get("versions")
    recorded = recorded if isinstance(recorded, dict) else {}
    return [k for k in LIBRARY_KEYS if recorded.get(k) is None or recorded.get(k) != now.get(k)]


def _logger(out: TextIO) -> Log:
    start = time.perf_counter()

    def log(message: str) -> None:
        print(f"[{time.perf_counter() - start:7.1f} s] {message}", file=out, flush=True)

    return log


def _headroom(reader: Callable[[], float | None], limit: float) -> Callable[[], object]:
    return lambda: require_headroom(reader, limit)


def _report_memory(log: Log) -> None:
    peak = peak_memory_mb()
    if peak is not None:
        log(f"peak working set {peak[0]:.0f} MB, peak private commit {peak[1]:.0f} MB")


# ----------------------------------------------------------------------------- commands


def _freeze_entry(ledger: Ledger) -> dict[str, Any] | None:
    for entry in ledger.entries():
        if entry["kind"] == "freeze":
            return entry
    return None


def cmd_freeze(paths: Paths, out: TextIO) -> int:
    ledger = Ledger(paths.ledger)
    try:
        existing = ledger.entries()
    except LedgerError as exc:
        print(f"ledger: BROKEN ({exc})", file=out)
        return EXIT_FAILED
    if existing:
        kinds = sorted({e["kind"] for e in existing})
        print(
            f"refusing to freeze: the ledger already has entries ({', '.join(kinds)}); "
            "one freeze per ledger",
            file=out,
        )
        return EXIT_FAILED
    problems: list[str] = []
    table = None
    tuned: Tuned | None = None
    doc: dict[str, Any] | None = None
    try:
        doc, tuned, _ = load_run_inputs(paths)
    except (AnchorsError, TunedError) as exc:
        problems.append(str(exc))
    if doc is not None and tuned is not None:
        problems += [f"anchors.json: {p}" for p in anchors_file_problems(paths, doc)]
        table = registered_table(run_design(tuned), tuned, doc)
    show_table = False
    if not paths.prereg.is_file():
        problems.append(f"{paths.prereg.name} does not exist")
    else:
        text = paths.prereg.read_text(encoding="utf-8")
        problems += [f"{paths.prereg.name}: {p}" for p in prereg_problems(text, table)]
        show_table = table is not None and not has_table(text, table)
    if not paths.manifest.is_file():
        problems.append(f"{paths.manifest.name} does not exist under data/")
    if problems or tuned is None:
        for line in problems:
            print(f"refusing to freeze: {line}", file=out)
        if show_table:
            print("\nthe registered-values table, to paste verbatim:\n", file=out)
            print(table, file=out)
        return EXIT_FAILED
    assert doc is not None
    hashes = hashes_now(paths)
    entry = ledger.append(
        "freeze",
        **hashes,
        seed_labels={"v2": list(V2_LABELS), "v3": list(V3_LABELS)},
        v2_prereg_sha256=doc["source"]["prereg_sha256"],
        design=asdict(run_design(tuned)) | {"gamma_variants": list(DESIGN.gamma_variants)},
        versions=library_versions(),
    )
    print(f"froze pre-registration {hashes['prereg_sha256']}", file=out)
    print(f"ledger head {entry['hash']} (record it outside this repository)", file=out)
    return EXIT_OK


def cmd_registered_table(paths: Paths, out: TextIO) -> int:
    """Print the registered-values table from ``DESIGN`` and ``anchors.json``; no data read."""
    doc, tuned, design = load_run_inputs(paths)
    print(registered_table(design, tuned, doc), file=out)
    return EXIT_OK


def cmd_quick(
    paths: Paths, out: TextIO, *, reader: Callable[[], float | None], limit: float
) -> int:
    print(report.QUICK_BANNER, file=out)
    log = _logger(out)
    stages = Stages(log)
    try:
        bind_manifest()
        doc, tuned, design = load_run_inputs(paths)
        problems = anchors_file_problems(paths, doc)
        if problems:
            print(f"not run: anchors.json: {'; '.join(problems)}", file=out)
            return EXIT_NOT_RUN
        sets, heldout = quick_sets()
        results = run_pipeline(
            sets,
            heldout,
            mode="quick",
            seeds=Seeds.quick(),
            hashes=hashes_now(paths),
            anchors_doc=doc,
            tuned=tuned,
            design=design,
            log=log,
            headroom=_headroom(reader, limit),
            stages=stages,
        )
    except (DataError, TunedError, AnchorsError, OSError) as exc:
        print(f"not run: {type(exc).__name__}: {exc}", file=out)
        return EXIT_NOT_RUN
    except GuardError as exc:
        print(f"paused: {exc}", file=out)
        return EXIT_REFUSED
    text = report.to_json(results)
    _, md, _ = render_documents(text)
    _write(paths.cache / "quick.json", text)
    _write(paths.cache / "quick.md", md)
    shown = [_shown(paths.cache / name, paths) for name in ("quick.json", "quick.md")]
    log(f"wrote {shown[0]} and {shown[1]}")
    for line in stages.summary():
        log(f"timing {line}")
    _report_memory(log)
    print(report.QUICK_BANNER, file=out)
    return EXIT_OK


def _shown(path: Path, paths: Paths) -> str:
    try:
        return path.relative_to(paths.root).as_posix()
    except ValueError:
        return path.name


def _readme_has_markers(paths: Paths) -> bool:
    if not paths.readme.is_file():
        return False
    text = paths.readme.read_text(encoding="utf-8")
    return report.README_BEGIN in text or report.README_END in text


def check_readme_markers(paths: Paths) -> None:
    """``report.MarkerError`` if the README carries result markers that cannot be spliced.

    A README with neither marker is accepted (its block is not written, as in ``publish``).
    """
    if _readme_has_markers(paths):
        report.readme_block_of(paths.readme.read_text(encoding="utf-8"))


def archive_path(paths: Paths, number: int) -> Path:
    """Where run ``number``'s ``results.json`` is kept: ``benchmarks/runs/results-run-{n}.json``.

    An existing file is not replaced: the name takes an ``-again`` suffix instead, as in v0.1.
    """
    path = paths.runs / f"results-run-{number}.json"
    while path.exists():
        path = path.with_name(path.stem + "-again.json")
    return path


def runs_block(
    paths: Paths,
    fulls: Sequence[Mapping[str, Any]],
    archive: Path,
    failed: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """``results["runs"]``: this run's number and archive path, the earlier ``full`` entries and
    the earlier attempts that read the held-out data and failed (``full-failed``: when, and the
    error's type only, since a message can hold a path)."""
    earlier = []
    for i, e in enumerate(fulls, start=1):
        verdicts = e.get("verdicts") or {}
        earlier.append(
            {
                "number": int(e.get("run_number", i)),
                "utc": e.get("utc"),
                "results_sha256": e.get("results_sha256"),
                "archive": e.get("archive"),
                "verdicts": {str(k): v for k, v in verdicts.items()},
            }
        )
    attempts = [
        {
            "utc": e.get("utc"),
            "error_type": str(e.get("error", "")).split(":", 1)[0].strip() or "unknown",
        }
        for e in failed
    ]
    return {
        "number": len(fulls) + 1,
        "archive": _shown(archive, paths),
        "earlier": earlier,
        "failed_attempts": attempts,
    }


def publish(paths: Paths, text: str, out: TextIO, archive: Path | None = None) -> str:
    """Write ``results.json``, ``RESULTS.md``, the README block and the archive copy.

    Everything is rendered and linted before the first file is written. ``archive`` (a full run)
    receives the same text as ``results.json``; it is created only if it does not exist, so an
    earlier run's copy cannot be replaced. Returns the results' sha256.
    """
    _, md, block = render_documents(text)
    readme_text = None
    if _readme_has_markers(paths):
        readme_text = report.splice_readme(paths.readme.read_text(encoding="utf-8"), block)
    _write(paths.results_json, text)
    _write(paths.results_md, md)
    if readme_text is not None:
        _write(paths.readme, readme_text)
        print(f"wrote the results block of {_shown(paths.readme, paths)}", file=out)
    else:
        print(
            f"{_shown(paths.readme, paths)} has no results block markers "
            f"({report.README_BEGIN} and {report.README_END}); its block was not written",
            file=out,
        )
    if archive is not None:
        archive.parent.mkdir(parents=True, exist_ok=True)
        with archive.open("xb") as handle:  # "x": fails rather than replace an existing file
            handle.write(text.encode("utf-8"))
        print(f"archived {_shown(archive, paths)}", file=out)
    return file_sha256(paths.results_json)


def _heldout_uses(ledger: Ledger) -> int:
    return sum(e["kind"] == "heldout-use" for e in ledger.entries())


def cmd_full(
    paths: Paths,
    head: str | None,
    out: TextIO,
    *,
    reader: Callable[[], float | None],
    limit: float,
) -> int:
    ledger = Ledger(paths.ledger)
    try:
        ledger.verify(head)
        freeze = _freeze_entry(ledger)
    except LedgerError as exc:
        print(f"refusing a full run: the ledger is broken ({exc})", file=out)
        return EXIT_FAILED
    if freeze is None:
        print("refusing a full run: no freeze entry in the ledger (run --freeze first)", file=out)
        return EXIT_FAILED
    if not paths.prereg.is_file():
        print(f"refusing a full run: {paths.prereg.name} does not exist", file=out)
        return EXIT_FAILED
    try:
        before = hashes_now(paths)
    except (OSError, ValueError) as exc:
        print(f"not run: {type(exc).__name__}: {exc}", file=out)
        return EXIT_NOT_RUN
    for name, what in (
        ("prereg_sha256", "the pre-registration"),
        ("anchors_sha256", "anchors.json"),
        ("manifest_sha256", "the data manifest"),
        ("code_sha256", "the code"),
    ):
        if before[name] is None or before[name] != freeze.get(name):
            print(f"refusing a full run: {what} differs from the freeze entry", file=out)
            return EXIT_FAILED
    try:
        changed = library_changes(freeze, library_versions())
    except (OSError, ValueError, ImportError) as exc:
        print(
            f"not run: the library versions cannot be read ({type(exc).__name__}: {exc})", file=out
        )
        return EXIT_NOT_RUN
    if changed:
        print(
            f"refusing a full run: the v0.1 or v0.2 library differs from the freeze entry "
            f"({', '.join(changed)})",
            file=out,
        )
        return EXIT_FAILED
    try:
        doc, tuned, design = load_run_inputs(paths)
        problems = anchors_file_problems(paths, doc)
        table_problem = registered_table_problem(paths)
    except (AnchorsError, TunedError, OSError, ValueError, UnicodeDecodeError) as exc:
        problems, table_problem = [f"{type(exc).__name__}: {exc}"], None
    if problems:
        print(f"refusing a full run: anchors.json: {'; '.join(problems)}", file=out)
        return EXIT_FAILED
    if table_problem is not None:  # checked before the held-out read
        print(f"refusing a full run: {table_problem}", file=out)
        return EXIT_FAILED
    try:  # checked before the held-out read: a broken marker after it would lose the results
        check_readme_markers(paths)
    except (report.MarkerError, OSError, UnicodeDecodeError) as exc:
        print(f"not run: the README results block cannot be written ({exc})", file=out)
        return EXIT_NOT_RUN
    entries = ledger.entries()
    fulls = [e for e in entries if e["kind"] == "full"]
    failed = [e for e in entries if e["kind"] == "full-failed" and e.get("heldout_read")]
    number = len(fulls) + 1
    archive = archive_path(paths, number)
    runs = runs_block(paths, fulls, archive, failed)
    prereg_sha = str(before["prereg_sha256"])
    log = _logger(out)
    stages = Stages(log)
    uses_before = _heldout_uses(ledger)

    def was_read() -> bool:
        """True once the gate has written its ``heldout-use`` line: a read has begun. A refusal by
        the gate (a changed file) writes no line, so it counts as nothing read."""
        try:
            return _heldout_uses(ledger) > uses_before
        except LedgerError:
            return True  # a ledger that no longer verifies: assume the worst

    def record_failure(error: str) -> None:
        ledger.append("full-failed", **before, error=error, heldout_read=was_read())

    try:
        bind_manifest()
        access = HeldoutAccess3(
            ledger,
            paths.prereg,
            paths.anchors,
            code_roots=paths.code_roots,
            manifest_path=paths.manifest,
        )
        sets, heldout = full_sets(access)
        results = run_pipeline(
            sets,
            heldout,
            mode="full",
            seeds=Seeds.full(prereg_sha, str(doc["source"]["prereg_sha256"])),
            hashes=before,
            anchors_doc=doc,
            tuned=tuned,
            design=design,
            log=log,
            headroom=_headroom(reader, limit),
            stages=stages,
            runs=runs,
        )
        text = report.to_json(results)
        _write(paths.unpublished, text)  # kept even if publishing fails: no second read needed
        log(f"wrote {_shown(paths.unpublished, paths)}")
        digest = publish(paths, text, out, archive=archive)
        after = hashes_now(paths)
        verdict_map = {
            f"{c['claim']} {c['row']}": c["verdict"] for c in results["claims"] if c["primary"]
        }
        ledger.append(
            "full",
            **before,
            code_sha256_after=after["code_sha256"],
            results_sha256=digest,
            verdicts=verdict_map,
            anchor_mismatch=bool(results["anchors"]["mismatch"]),
            versions=library_versions(),
            run_number=number,
            archive=_shown(archive, paths),
        )
    except GuardError as exc:
        if not was_read():  # a pause while fitting: nothing held out was read, so no record
            print(f"full run paused before any held-out read; nothing recorded: {exc}", file=out)
            return EXIT_REFUSED
        record_failure(f"paused: {exc}")
        print(f"full run paused and recorded: {exc}", file=out)
        return EXIT_REFUSED
    except BaseException as exc:
        error = (
            "interrupted" if isinstance(exc, KeyboardInterrupt) else f"{type(exc).__name__}: {exc}"
        )
        if not was_read():  # nothing held out was read: not a run, whatever the error's type
            print(f"not run: {error}", file=out)
            if isinstance(exc, (DataError, HeldoutError, TunedError, OSError)):
                return EXIT_NOT_RUN
            raise
        record_failure(error)
        print(f"full run failed and was recorded: {error}", file=out)
        raise
    ledger.verify()
    for line in stages.summary():
        log(f"timing {line}")
    print(f"full run recorded; ledger head {ledger.head()}", file=out)
    _report_memory(log)
    return EXIT_OK


def _anchor_problems_in_results(parsed: Mapping[str, Any], doc: Mapping[str, Any]) -> list[str]:
    """The stored anchor table against ``anchors.json`` and ``results.json``'s own numbers."""
    problems: list[str] = []
    stored = parsed.get("anchors")
    if not isinstance(stored, dict) or not stored.get("compared"):
        if parsed.get("mode") == "full":
            problems.append("a full run's results.json has no anchor comparison")
        return problems
    rebuilt = [r.to_dict() for r in anchors_mod.compare(parsed, doc)]
    if stored.get("rows") != rebuilt:
        problems.append("the stored anchor rows are not what results.json and anchors.json give")
    mismatch = anchors_mod.has_mismatch(rebuilt)
    if stored.get("mismatch") != mismatch:
        problems.append(f"the stored anchor mismatch flag is not {mismatch}")
    if stored.get("tolerance") != ANCHOR_TOL:
        problems.append("the stored anchor tolerance is not the registered one")
    src = doc["source"]
    if stored.get("source") != {
        k: src[k] for k in ("prereg_sha256", "results_sha256", "ledger_head")
    }:
        problems.append("the stored anchor source is not the one in anchors.json")
    for c in parsed.get("claims", []):
        if c.get("primary") and bool(c.get("anchor_mismatch")) != mismatch:
            problems.append(f"{c['claim']} {c['row']}: its anchor flag is not {mismatch}")
    return problems


def check_published(paths: Paths, ledger: Ledger, out: TextIO) -> int:
    """The published documents against ``results.json``, ``anchors.json`` and the ledger."""
    fulls = [e for e in ledger.entries() if e["kind"] == "full"]
    if not paths.results_json.exists() and not fulls:
        print("results: none published yet", file=out)
        return EXIT_OK
    problems: list[str] = []
    if not fulls:
        problems.append("results.json is there but the ledger has no full run")
    for e in fulls:  # each run's archived copy must still be the results it recorded
        if not e.get("archive"):
            continue
        copy = paths.root / str(e["archive"])
        if not copy.is_file():
            problems.append(f"the archived copy {e['archive']} is missing")
        elif file_sha256(copy) != e.get("results_sha256"):
            problems.append(f"the archived copy {e['archive']} differs from its ledger digest")
    if not paths.results_json.exists():
        problems.append("results.json is missing")
    else:
        digest = file_sha256(paths.results_json)
        if fulls and fulls[-1].get("results_sha256") != digest:
            problems.append(
                "results.json differs from the digest the ledger recorded for the last full run"
            )
        try:
            parsed, md, block = render_documents(paths.results_json.read_bytes().decode("utf-8"))
        except (ValueError, KeyError, TypeError) as exc:
            problems.append(f"results.json cannot be rendered: {exc}")
        else:
            if not paths.results_md.exists():
                problems.append("RESULTS.md is missing")
            elif paths.results_md.read_bytes().decode("utf-8").replace("\r\n", "\n") != md:
                problems.append("RESULTS.md is not what results.json generates")
            if paths.readme.is_file() and not _readme_has_markers(paths):
                problems.append(
                    f"{_shown(paths.readme, paths)} has no results block markers, so its block "
                    "cannot be compared with results.json"
                )
            if _readme_has_markers(paths):
                try:
                    current = report.readme_block_of(paths.readme.read_text(encoding="utf-8"))
                except report.MarkerError as exc:
                    problems.append(str(exc))
                else:
                    if current != block:
                        problems.append(
                            "the README results block is not what results.json generates"
                        )
            for c in parsed.get("claims", []):
                try:
                    rebuilt = verdict_of_claim(c)
                except (KeyError, ValueError, TypeError) as exc:
                    problems.append(
                        f"{c.get('claim')} {c.get('row')}: its label cannot be rebuilt ({exc})"
                    )
                    continue
                if c.get("primary") and rebuilt != c.get("verdict"):
                    problems.append(
                        f"{c['claim']} {c['row']}: stored label {c.get('verdict')!r} is not what "
                        "its intervals give"
                    )
            try:
                doc = anchors_mod.load_anchors(paths.anchors)
                problems += _anchor_problems_in_results(parsed, doc)
            except (AnchorsError, KeyError, TypeError) as exc:
                problems.append(f"the anchors cannot be compared ({exc})")
    if problems:
        for line in problems:
            print(f"results: FAILED ({line})", file=out)
        return EXIT_FAILED
    print(f"results: OK ({len(fulls)} full runs recorded; documents match results.json)", file=out)
    return EXIT_OK


def orphan_reads(entries: Sequence[Mapping[str, Any]]) -> int:
    """How many ``heldout-use`` lines are not followed at once by a ``full`` or ``full-failed``.

    A read with no recorded outcome means the process died between the read and its record (a
    kill, a power cut), so the held-out data was read and nothing says what came of it.
    """
    bare = 0
    for i, e in enumerate(entries):
        follower = entries[i + 1]["kind"] if i + 1 < len(entries) else None
        if e["kind"] == "heldout-use" and follower not in ("full", "full-failed"):
            bare += 1
    return bare


def cmd_check(paths: Paths, head: str | None, out: TextIO) -> int:
    ledger = Ledger(paths.ledger)
    try:
        ledger.verify(head)
    except LedgerError as exc:
        print(f"ledger: BROKEN ({exc})", file=out)
        return EXIT_FAILED
    entries = ledger.entries()
    print(f"ledger: OK ({len(entries)} entries, head {ledger.head()[:16]}...)", file=out)
    print(f"held-out reads recorded: {ledger.heldout_evaluations()}", file=out)
    status = EXIT_OK
    failures = sum(e["kind"] == "full-failed" for e in entries)
    if failures:
        print(f"full runs that failed after a held-out read or paused: {failures}", file=out)
    bare = orphan_reads(entries)
    if bare:
        print(
            f"held-out reads: FAILED ({bare} heldout-use line(s) with no full or full-failed "
            "line after them: the run ended without a record)",
            file=out,
        )
        status = EXIT_FAILED
    doc: dict[str, Any] | None = None
    try:
        doc = anchors_mod.load_anchors(paths.anchors)
    except AnchorsError as exc:
        print(f"anchors: FAILED ({exc})", file=out)
        status = EXIT_FAILED
    if doc is not None:
        problems = anchors_file_problems(paths, doc)
        if problems:
            for line in problems:
                print(f"anchors: FAILED ({line})", file=out)
            status = EXIT_FAILED
        else:
            print(
                f"anchors: OK ({len(doc['anchors'])} anchors, digest and manifest match)", file=out
            )
    now = hashes_now(paths)
    freeze = _freeze_entry(ledger)
    if freeze is None:
        shown = (now["prereg_sha256"] or "no file")[:16]
        print(f"prereg: NOT FROZEN (no freeze entry; the document hashes to {shown})", file=out)
        published = check_published(paths, ledger, out)
        return status if status != EXIT_OK else published
    if now["prereg_sha256"] != freeze.get("prereg_sha256"):
        print("prereg: CHANGED since the freeze", file=out)
        status = EXIT_FAILED
    else:
        print(f"prereg: MATCH ({str(now['prereg_sha256'])[:16]}...)", file=out)
    if now["code_sha256"] == freeze.get("code_sha256"):
        print("code: UNCHANGED since the freeze", file=out)
    else:
        print(
            "code: CHANGED since the freeze (reported, not a failure; --full would refuse)",
            file=out,
        )
    for name, label in (("anchors_sha256", "anchors.json"), ("manifest_sha256", "manifest")):
        if now[name] != freeze.get(name):
            print(f"{label}: CHANGED since the freeze", file=out)
            status = EXIT_FAILED
    changed = library_changes(freeze, library_versions())
    if changed:
        print(
            f"libraries: CHANGED since the freeze ({', '.join(changed)}; reported, not a failure; "
            "--full would refuse)",
            file=out,
        )
    else:
        print(
            "libraries: UNCHANGED since the freeze (v0.1 and v0.2 versions and code hashes)",
            file=out,
        )
    missing = [k for k in HASH_KEYS if k not in freeze]
    if missing:
        print(f"freeze: the entry does not record {', '.join(missing)}", file=out)
        status = EXIT_FAILED
    try:
        table_problem = registered_table_problem(paths)
    except (AnchorsError, TunedError, OSError, ValueError, UnicodeDecodeError) as exc:
        table_problem = f"{type(exc).__name__}: {exc}"
    if table_problem is None:
        print("registered values: MATCH the pre-registration", file=out)
    else:
        print(f"registered values: DIFFER ({table_problem})", file=out)
        status = EXIT_FAILED
    published = check_published(paths, ledger, out)
    return status if status != EXIT_OK else published


# ----------------------------------------------------------------------------- main


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Any:
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="run.py",
        description="closed-loop v0.3 on C-MAPSS (SIMULATED data: NASA's C-MAPSS model, not "
        "field data). With no flag: the full run.",
        epilog="exit codes: 0 done, 1 check failed or refused, 2 usage, 3 refused or paused, "
        "4 not run",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="the full run (also the default)")
    mode.add_argument("--quick", action="store_true", help="dev units only; no ledger")
    mode.add_argument("--check", action="store_true", help="verify the ledger and the results")
    mode.add_argument("--freeze", action="store_true", help="record the freeze entry")
    # prints the registered-values table for the pre-registration; reads no data and no ledger
    mode.add_argument("--registered-table", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--lock", metavar="PATH", help="heavy-run lock file")
    parser.add_argument("--head", metavar="HASH", help="expected ledger head, to detect truncation")
    parser.add_argument(
        "--limit", type=float, default=COMMIT_LIMIT_PCT, help="commit-charge limit in percent"
    )
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    return parser


def _heavy(
    lock: str | None, mode: str, reader: Callable[[], float | None], limit: float
) -> AbstractContextManager[object]:
    """The commit-charge guard at ``limit``, then the heavy-run lock.

    With ``--lock`` that file is the lock; otherwise ``closed_loop_v3.audit.heavy_run`` takes the
    lock named by ``CLOSED_LOOP_V3_LOCK`` (none if unset) and applies the 88% guard again, so a
    ``--limit`` above 88 does not raise the ceiling.
    """
    task = f"benchmarks/run.py --{mode}"
    require_headroom(reader, limit)
    if lock:
        return HeavyRunLock(Path(lock), OWNER, task)
    return heavy_run(OWNER, task, reader=reader)


def main(
    argv: Sequence[str] | None = None,
    *,
    commit_reader: Callable[[], float | None] = commit_charge_percent,
    out: TextIO | None = None,
) -> int:
    stream = out if out is not None else sys.stdout
    args = build_parser().parse_args(argv)
    paths = Paths(Path(args.root).resolve())
    try:
        if args.registered_table:
            return cmd_registered_table(paths, stream)
        if args.check:
            return cmd_check(paths, args.head, stream)
        if args.freeze:
            return cmd_freeze(paths, stream)
    except (OSError, ValueError, LedgerError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=stream)
        return EXIT_NOT_RUN
    mode = "quick" if args.quick else "full"
    try:
        guard = _heavy(args.lock, mode, commit_reader, args.limit)
        with guard:
            if mode == "quick":
                return cmd_quick(paths, stream, reader=commit_reader, limit=args.limit)
            return cmd_full(paths, args.head, stream, reader=commit_reader, limit=args.limit)
    except GuardError as exc:
        print(f"refused: {exc}", file=stream)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    raise SystemExit(main())
