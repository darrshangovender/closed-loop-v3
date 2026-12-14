"""Helpers shared by the packet A tests: made-up fleets, a stub method, and a literal reference.

``step_replay3`` is a step-by-step reading of the schedule in ``closed_loop_v2.replay`` (docstring)
with the two changes of ADR 0001 section 3: a life in ``probes`` is never replaced, and every
resolved life is shown to the method as a ``LifeObservation``. It shares no code with ``replay3``
beyond v0.2's ``life_labels`` (the labels are v0.2's by definition).
"""

from __future__ import annotations

import math
from collections.abc import Collection
from pathlib import Path

import numpy as np
import pytest
from closed_loop_v2.conformal import Quantiles, Status, life_labels
from closed_loop_v2.estimator import Prediction
from closed_loop_v2.policy import BoundRule
from closed_loop_v2.replay import End, LifeRun, ReplayRun
from closed_loop_v2.types import Trajectory
from numpy.typing import NDArray

from closed_loop_v3.observation import LifeObservation

INF = math.inf


def traj(n: int, unit: int = 1) -> Trajectory:
    return Trajectory(
        "FD001", unit, "train", np.arange(1, n + 1), np.zeros((n, 3)), np.zeros((n, 21)), 0
    )


def life(m: list[float] | NDArray[np.float64], s: float | list[float] = 1.0, unit: int = 1):
    m_arr = np.asarray(m, dtype=np.float64)
    s_arr = np.broadcast_to(np.asarray(s, dtype=np.float64), m_arr.shape).copy()
    return traj(m_arr.size, unit), Prediction(m_arr, s_arr)


def random_fleet(rng: np.random.Generator, n_lives: int, max_len: int = 25, cap: int | None = None):
    """Lives whose estimate is the true remaining life plus noise; the truth is capped at cap."""
    out = []
    for u in range(n_lives):
        n = int(rng.integers(1, max_len))
        rul = np.arange(n - 1, -1, -1, dtype=np.float64)
        m = rul + rng.normal(0.0, 3.0, size=n)
        s = rng.uniform(1.0, 4.0, size=n)
        t, p = life(m, list(s), unit=u + 1)
        out.append((t if cap is None else t.capped(cap), p))
    return out


class Stub3:
    """A stateful Method3: ``q_lo`` drops by ``step`` after every observed life; records every
    observation with the quantiles in force when it was made."""

    def __init__(self, q_lo: float = 0.0, q_hi: float = 1.0, step: float = 0.5) -> None:
        self.q = Quantiles(q_lo, q_hi)
        self.step = step
        self.calls: list[tuple[LifeObservation, Quantiles]] = []

    def quantiles(self) -> Quantiles:
        return self.q

    def observe(self, obs: LifeObservation) -> None:
        self.calls.append((obs, self.q))
        self.q = Quantiles(self.q.q_lo - self.step, self.q.q_hi + self.step)


def step_replay3(
    lives, method, rule: BoundRule | None, *, k: int, order, probes: Collection[int] = ()
) -> ReplayRun:
    """The schedule one global step at a time; a probe is never replaced."""
    queue = [int(i) for i in order]
    nxt = 0
    slots: list[dict | None] = [None] * k
    done: dict[int, LifeRun] = {}
    resolved: list[int] = []

    def take(j: int, at: int) -> None:
        nonlocal nxt
        if nxt < len(queue):
            idx = queue[nxt]
            nxt += 1
            slots[j] = {"life": idx, "row": 0, "start": at, "lo": [], "hi": []}
        else:
            slots[j] = None

    for j in range(k):
        take(j, 0)
    step = 0
    changes = 0
    while any(s is not None for s in slots):
        q = method.quantiles()  # as it stands at the start of the step
        ended: list[tuple[int, End]] = []
        for j in range(k):
            s = slots[j]
            if s is None:
                continue
            t, p = lives[s["life"]]
            i = s["row"]
            lo_i = p.m[i] + p.s[i] * q.q_lo
            hi_i = p.m[i] + p.s[i] * q.q_hi
            if t.rul_cap is not None:  # both ends limited to the cap of the truth
                lo_i, hi_i = min(lo_i, t.rul_cap), min(hi_i, t.rul_cap)
            s["lo"].append(lo_i)
            s["hi"].append(hi_i)
            replace = rule is not None and s["life"] not in probes and lo_i <= rule.h
            if replace:
                ended.append((j, "replaced"))
            elif i == t.n - 1:
                ended.append((j, "failed"))
            else:
                s["row"] = i + 1
        for j, end in ended:  # slot order
            s = slots[j]
            assert s is not None
            t, p = lives[s["life"]]
            tau = s["row"]
            lo = np.full(t.n, np.nan)
            hi = np.full(t.n, np.nan)
            lo[: tau + 1] = s["lo"]
            hi[: tau + 1] = s["hi"]
            cap = math.inf if t.rul_cap is None else float(t.rul_cap)
            rul = t.rul()
            labels = life_labels(
                rul, p, lo, hi, replaced_at=tau if end == "replaced" else None, cap=cap
            )
            truth = np.array(
                [Status.HIT if lo[i] <= rul[i] <= hi[i] else Status.MISS for i in range(tau + 1)],
                dtype=np.int8,
            )
            method.observe(
                LifeObservation(
                    life=s["life"],
                    end=end,
                    tau=tau,
                    probe=s["life"] in probes,
                    labels=labels,
                    truth_status=truth,
                    m=p.m[: tau + 1],
                    s=p.s[: tau + 1],
                    lo=lo[: tau + 1],
                    hi=hi[: tau + 1],
                    cap=cap,
                )
            )
            done[s["life"]] = LifeRun(
                end, tau, lo[: tau + 1], hi[: tau + 1], slot=j, start_step=s["start"], end_step=step
            )
            resolved.append(s["life"])
            take(j, step + 1)
        step += 1
        if method.quantiles() != q:
            changes += 1
    return ReplayRun(tuple(done[i] for i in range(len(lives))), tuple(resolved), step, changes)


# ----------------------------------------------------------------------------- comparisons


def runs_identical(a: ReplayRun, b: ReplayRun) -> bool:
    """Every life (end, tau, bounds, slot, start, end), the order, the steps and the changes."""
    return (
        a.same_lives(b)
        and a.resolved == b.resolved
        and a.n_steps == b.n_steps
        and a.quantile_changes == b.quantile_changes
        and all(
            (x.slot, x.start_step, x.end_step) == (y.slot, y.start_step, y.end_step)
            for x, y in zip(a.lives, b.lives, strict=True)
        )
    )


def _same_array(a: NDArray | None, b: NDArray | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a.dtype == b.dtype and np.array_equal(a, b)


def obs_identical(a: LifeObservation, b: LifeObservation) -> bool:
    return (
        (a.life, a.end, a.tau, a.probe, a.cap) == (b.life, b.end, b.tau, b.probe, b.cap)
        and a.labels.observed_failure == b.labels.observed_failure
        and _same_array(a.labels.status, b.labels.status)
        and _same_array(a.labels.scores, b.labels.scores)
        and _same_array(a.truth_status, b.truth_status)
        and all(_same_array(getattr(a, f), getattr(b, f)) for f in ("m", "s", "lo", "hi"))
    )


def stubs_identical(a: Stub3, b: Stub3) -> bool:
    return len(a.calls) == len(b.calls) and all(
        qa == qb and obs_identical(oa, ob)
        for (oa, qa), (ob, qb) in zip(a.calls, b.calls, strict=True)
    )


# ----------------------------------------------------------------------------- real data access

REPO_MANIFEST = Path(__file__).resolve().parents[1] / "data" / "MANIFEST.json"


def manifest_skip_reason(mp: pytest.MonkeyPatch) -> str | None:
    """Make the C-MAPSS data layer usable from a non-editable install of closed-loop-v2.

    v0.2 looks for ``data/MANIFEST.json`` next to its own source tree, and a wheel or git install
    does not carry that file. If it is missing, this points ``paths.MANIFEST_PATH`` at this
    repository's copy (``data/MANIFEST.json``) for the life of ``mp``. It returns a reason to skip
    when the data files are still not available, and ``None`` when they are.
    """
    from closed_loop_v2.data import paths

    if not paths.MANIFEST_PATH.is_file() and REPO_MANIFEST.is_file():
        mp.setattr(paths, "MANIFEST_PATH", REPO_MANIFEST)
        paths.manifest.cache_clear()
    if not paths.data_available():
        return f"C-MAPSS files not found ({paths.DATA_ENV} or data/cmapss)"
    return None
