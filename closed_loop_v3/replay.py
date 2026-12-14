"""The fleet replay with observations (docs/adr/0001-design.md, section 3).

``replay3`` is v0.2's ``closed_loop_v2.replay.replay`` with two changes. A resolved life is handed
to ``method.observe`` as a ``LifeObservation`` instead of ``observe_life`` getting its labels, and a
life whose index is in ``probes`` is never replaced: the rule is switched off for it, so it runs to
its last row and ends in a failure with exact labels.

The schedule and the jump algorithm are v0.2's, described in the docstring of
``closed_loop_v2.replay``: slots take lives in ``order``; on each global step every occupied slot
processes its next row with the quantiles as they stand at the start of the step; lives that end in
a step are resolved in slot order; a freed slot takes the next life on the following step. As
there, the replay jumps from one resolution to the next instead of walking every step, which is
exact because ``method.quantiles()`` has no side effects and changes only when a life is resolved.
A test checks ``replay3`` against a literal step-by-step loop, and, with ``probes=()`` and a
``V2Adapter``, against v0.2's ``replay`` bit for bit.

The result is v0.2's ``ReplayRun``, so v0.2's metrics apply unchanged. The slot bookkeeping and the
end-of-life search are v0.2's own (``_Slot``, ``_first_end``, ``_check_order``), imported so that
there is one copy of them.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence

import numpy as np
from closed_loop_v2.conformal import Quantiles, cap_of, interval_ends, life_labels
from closed_loop_v2.policy import BoundRule
from closed_loop_v2.replay import (
    LifeRun,
    Lives,
    ReplayRun,
    _check_order,
    _first_end,
    _Slot,
    check_lives,
)
from numpy.typing import NDArray

from closed_loop_v3.observation import LifeObservation, Method3, truth_status_of

__all__ = ["replay3"]


def _check_probes(probes: Collection[int], n_lives: int) -> frozenset[int]:
    out = set()
    for p in probes:
        if isinstance(p, bool) or int(p) != p:
            raise ValueError(f"probe indices must be whole numbers, got {p!r}")
        if not 0 <= int(p) < n_lives:
            raise ValueError(f"probe index {p} is outside 0..{n_lives - 1}")
        out.add(int(p))
    return frozenset(out)


def _readonly(a: NDArray[np.float64]) -> NDArray[np.float64]:
    out = np.array(a, dtype=np.float64, copy=True)
    out.flags.writeable = False
    return out


def replay3(
    lives: Lives,
    method: Method3,
    rule: BoundRule | None,
    *,
    k: int,
    order: Sequence[int] | NDArray[np.intp],
    probes: Collection[int] = (),
) -> ReplayRun:
    """Run the fleet schedule and return every life's rows and bounds (ADR 0001, section 3).

    ``rule=None`` is the open loop: no life is replaced and every life ends in a failure at its last
    row. A life whose index is in ``probes`` is treated the same way in the closed loop. After each
    resolved life ``method.observe`` gets a ``LifeObservation``. ``method`` is updated in place.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    check_lives(lives)
    n_lives = len(lives)
    queue = _check_order(order, n_lives)
    probe_lives = _check_probes(probes, n_lives)
    ms = [pred.m for _, pred in lives]
    ss = [pred.s for _, pred in lives]
    ns = [traj.n for traj, _ in lives]
    caps = [cap_of(traj) for traj, _ in lives]
    done: list[LifeRun | None] = [None] * n_lives
    resolved: list[int] = []
    slots: list[_Slot | None] = [None] * k
    nxt = 0
    step = 0

    def start(slot: int, at: int) -> None:
        nonlocal nxt
        if nxt < n_lives:
            life = queue[nxt]
            nxt += 1
            n = ns[life]
            slots[slot] = _Slot(life, 0, at, np.full(n, np.nan), np.full(n, np.nan))
        else:
            slots[slot] = None

    for j in range(k):
        start(j, 0)

    q = method.quantiles()
    changes = 0
    while True:
        active = [(j, s) for j, s in enumerate(slots) if s is not None]
        if not active:
            break
        for _, s in active:
            if s.plan_q != q:
                m, sd = ms[s.life], ss[s.life]
                lo_rest = interval_ends(m[s.cur :], sd[s.cur :], q, caps[s.life])[0]
                life_rule = None if s.life in probe_lives else rule
                s.offset, s.end = _first_end(lo_rest, life_rule, ns[s.life] - 1 - s.cur)
                s.plan_q = q
        jump = min(s.offset for _, s in active)
        ended: list[int] = []
        for j, s in active:
            rows = slice(s.cur, s.cur + jump + 1)
            m, sd = ms[s.life], ss[s.life]
            s.lo[rows], s.hi[rows] = interval_ends(m[rows], sd[rows], q, caps[s.life])
            if s.offset == jump:
                ended.append(j)
            else:
                s.cur += jump + 1
                s.offset -= jump + 1
        step += jump  # the step at which the earliest lives end
        for j in ended:  # slot order
            s_end = slots[j]
            assert s_end is not None
            s = s_end
            tau = s.cur + jump
            traj, pred = lives[s.life]
            rul = traj.rul()
            cap = math.inf if traj.rul_cap is None else float(traj.rul_cap)
            labels = life_labels(
                rul,
                pred,
                s.lo,
                s.hi,
                replaced_at=tau if s.end == "replaced" else None,
                cap=cap,
            )
            lo_run = s.lo[: tau + 1].copy()
            hi_run = s.hi[: tau + 1].copy()
            method.observe(
                LifeObservation(
                    life=s.life,
                    end=s.end,
                    tau=tau,
                    probe=s.life in probe_lives,
                    labels=labels,
                    truth_status=truth_status_of(rul, lo_run, hi_run),
                    m=_readonly(pred.m[: tau + 1]),
                    s=_readonly(pred.s[: tau + 1]),
                    lo=_readonly(lo_run),
                    hi=_readonly(hi_run),
                    cap=cap,
                )
            )
            done[s.life] = LifeRun(
                s.end,
                tau,
                lo_run,
                hi_run,
                slot=j,
                start_step=s.start_step,
                end_step=step,
            )
            resolved.append(s.life)
            start(j, step + 1)
        step += 1
        new_q: Quantiles = method.quantiles()
        if new_q != q:
            changes += 1
        q = new_q

    out = tuple(d for d in done if d is not None)
    if len(out) != n_lives:  # pragma: no cover - the schedule resolves every life
        raise RuntimeError("the replay did not resolve every life")
    return ReplayRun(out, tuple(resolved), step, changes)
