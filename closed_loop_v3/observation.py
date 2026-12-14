"""What a method is shown about an ended life (docs/adr/0001-design.md, section 3).

v0.2's replay hands a method only ``LifeLabels``: the labels a replacement policy leaves visible.
v0.3's arms need more, so ``replay3`` hands them a ``LifeObservation``: the same labels plus the
rows, the bounds as issued, the cap, whether the life was a probe, and ``truth_status``, the label
an as-found inspection of the removed part would give.

``V2Adapter`` lets a v0.2 method (V1, V2L, V3L) run under ``replay3`` unchanged: it forwards
``obs.labels`` to ``observe_life``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from closed_loop_v2.conformal import LifeLabels, Method, Quantiles, Status
from numpy.typing import ArrayLike, NDArray

__all__ = ["LifeObservation", "Method3", "V2Adapter", "truth_status_of"]


@dataclass(frozen=True, eq=False)
class LifeObservation:
    """One resolved life, as ``replay3`` shows it to a method (ADR 0001, section 3).

    ``life`` indexes the ``lives`` argument of ``replay3``. ``tau`` is the last row the life
    contributed; every per-row array has ``tau + 1`` entries, rows ``0..tau``. ``labels`` is exactly
    what v0.2's ``replay`` would have passed to ``observe_life``. ``truth_status`` is ``Status.HIT``
    or ``Status.MISS`` from the capped truth (see ``truth_status_of``); on an observed failure it
    equals ``labels.status``. ``lo`` and ``hi`` are the bounds as issued. ``cap`` is ``math.inf``
    for an uncapped trajectory. ``probe`` is True when the policy was switched off for this life.
    The arrays are read-only copies.
    """

    life: int
    end: Literal["replaced", "failed"]
    tau: int
    probe: bool
    labels: LifeLabels
    truth_status: NDArray[np.int8]
    m: NDArray[np.float64]
    s: NDArray[np.float64]
    lo: NDArray[np.float64]
    hi: NDArray[np.float64]
    cap: float


class Method3(Protocol):
    """What ``replay3`` needs from a method: v0.2's ``quantiles`` and a richer ``observe``.

    ``quantiles`` must have no side effects, as for v0.2's ``Method``.
    """

    def quantiles(self) -> Quantiles: ...

    def observe(self, obs: LifeObservation) -> None: ...


class V2Adapter:
    """Run a v0.2 method under ``replay3``: ``observe(obs)`` is ``method.observe_life(obs.labels)``.

    The wrapped method stays reachable as ``method`` (for ``alpha_t`` and ``pool`` of an adaptive
    one).
    """

    def __init__(self, method: Method) -> None:
        self.method = method

    def quantiles(self) -> Quantiles:
        return self.method.quantiles()

    def observe(self, obs: LifeObservation) -> None:
        self.method.observe_life(obs.labels)


def truth_status_of(
    rul: ArrayLike, lo: NDArray[np.float64], hi: NDArray[np.float64]
) -> NDArray[np.int8]:
    """``Status.HIT`` where ``lo <= rul <= hi`` and ``Status.MISS`` elsewhere, per row of ``lo``.

    ``rul`` is the capped truth of the whole trajectory (``Trajectory.rul()``); only its first
    ``len(lo)`` entries are read. This is the label an as-found inspection would give (ADR 0001,
    section 3). It is the formula ``life_labels`` uses for an observed failure.
    """
    n = lo.shape[0]
    r = np.asarray(rul, dtype=np.float64)
    if hi.shape != (n,) or r.ndim != 1 or r.shape[0] < n:
        raise ValueError("lo and hi must have equal length, and rul at least as many rows")
    r = r[:n]
    hit = (lo <= r) & (r <= hi)
    return np.where(hit, Status.HIT, Status.MISS).astype(np.int8)
