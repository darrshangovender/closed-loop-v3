"""The adaptive arms VO, VR and VP (docs/adr/0001-design.md, section 4).

Every arm starts from V1's calibration draw as its pool and ``alpha_t = alpha``, updates once per
resolved life with ``alpha_t += gamma (alpha - miss)``, and adds one uniformly drawn score to its
pool after an observed failure. They are all subclasses of v0.2's ``AdaptiveConformal``, so the
quantiles, the window, the random stream (``default_rng([seed, 4001, 7])``) and the ``alpha_t``
arithmetic are v0.2's own; they differ only in the ``miss`` they feed the update, and in which lives
they read.

* **VO** (``OracleACI``): v0.2's ``rule="naive"`` fed ``LifeLabels(truth_status, observed_failure,
  scores)``. No new update code.
* **VR** (``RedistributeACI``): the known miss where v0.2's label is exact, and where the label is
  censored its conditional expectation under the pool's score distribution given what is known
  (Efron's redistribution to the right); see ``redistributed_misses``.
* **VP** (``ProbeACI``): V2L's update, on probe lives only. Every other life is ignored.

``probe_set`` draws which lives are probes in one fleet order.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from closed_loop_v2.conformal import (
    AdaptiveConformal,
    CalibPairs,
    LifeLabels,
    Status,
    calibration_scores,
)
from numpy.typing import NDArray

from closed_loop_v3.observation import LifeObservation

__all__ = [
    "OracleACI",
    "ProbeACI",
    "RedistributeACI",
    "make_vo",
    "make_vp",
    "make_vr",
    "probe_set",
    "redistributed_misses",
]


class _ObservingACI(AdaptiveConformal):
    """An ``AdaptiveConformal`` (rule ``"naive"``) whose update takes a miss rate it computes.

    ``_apply`` is v0.2's ``observe_life`` with the miss supplied: the same ``alpha_t`` arithmetic,
    the same pool rule and the same random stream.
    """

    def __init__(
        self,
        initial_scores: NDArray[np.float64] | Sequence[float],
        *,
        alpha: float = 0.10,
        gamma: float = 0.02,
        window: int = 500,
        seed: int,
    ) -> None:
        super().__init__(
            initial_scores, alpha=alpha, gamma=gamma, window=window, rule="naive", seed=seed
        )

    def _apply(self, miss: float | None, labels: LifeLabels) -> None:
        """``alpha_t += gamma (alpha - miss)`` unless ``miss`` is None; then the pool step."""
        if miss is not None:
            self._alpha_t += self.gamma * (self.alpha - miss)
        if labels.observed_failure:
            if labels.scores is None or labels.scores.size == 0:
                raise ValueError("an observed failure needs its scores")
            self._pool.append(float(labels.scores[int(self._rng.integers(labels.scores.size))]))


# ---------------------------------------------------------------- VO


class OracleACI(_ObservingACI):
    """VO: V2L's update with the true label of every row (``truth_status``) in place of v0.2's.

    The update is ``AdaptiveConformal.observe_life`` itself, called with
    ``LifeLabels(obs.truth_status, obs.labels.observed_failure, obs.labels.scores)``.
    """

    def observe(self, obs: LifeObservation) -> None:
        self.observe_life(
            LifeLabels(obs.truth_status, obs.labels.observed_failure, obs.labels.scores)
        )


def make_vo(
    calib: CalibPairs,
    *,
    seed: int,
    alpha: float = 0.10,
    gamma: float = 0.02,
    window: int = 500,
) -> OracleACI:
    """VO: the pool starts from V1's draw, and every row counts with its true label."""
    return OracleACI(
        calibration_scores(calib, seed=seed), alpha=alpha, gamma=gamma, window=window, seed=seed
    )


# ---------------------------------------------------------------- VR


def _frac(
    sorted_pool: NDArray[np.float64], x: NDArray[np.float64], side: Literal["left", "right"]
) -> NDArray[np.float64]:
    """Fraction of the pool strictly below (``side="left"``) or at or below (``"right"``) ``x``."""
    return np.asarray(np.searchsorted(sorted_pool, x, side=side) / sorted_pool.size)


def redistributed_misses(
    obs: LifeObservation, pool: Sequence[float] | NDArray[np.float64]
) -> NDArray[np.float64]:
    """VR's per-row miss terms for one life (ADR 0001, section 4), rows ``0..tau``.

    A row whose v0.2 label is exact gives ``1.0`` for ``MISS`` and ``0.0`` for ``HIT``. A censored
    row (``UNKNOWN`` or ``LOWER_HIT``) gives ``e_i``, with ``b_i = tau - i``,
    ``a_i = (b_i - m_i) / s_i``, ``l_i = (lo_i - m_i) / s_i``, ``u_i = (hi_i - m_i) / s_i``,
    ``F_lt`` the fraction of ``pool`` strictly below a point and ``F_le`` the fraction at or below:

    * ``d_i = 1 - F_lt(a_i)``; where ``d_i = 0`` the row is left out and its term is NaN;
    * ``up_i = 1 - F_le(u_i)``, or ``0`` when ``hi_i >= cap``;
    * ``UNKNOWN``: ``e_i = [max(F_lt(l_i) - F_lt(a_i), 0) + up_i] / d_i``;
    * ``LOWER_HIT``: ``e_i = up_i / d_i``;
    * ``e_i`` is clipped to ``[0, 1]``.

    The mean of the non-NaN terms is VR's ``miss`` for the life. An empty pool leaves every
    censored row out.
    """
    st = obs.labels.status
    n = st.shape[0]
    if n != obs.tau + 1:
        raise ValueError("the labels must cover rows 0..tau")
    out = np.where(st == Status.MISS, 1.0, 0.0)
    censored = (st == Status.UNKNOWN) | (st == Status.LOWER_HIT)
    if not censored.any():
        return out
    sorted_pool = np.sort(np.asarray(pool, dtype=np.float64).ravel())
    if sorted_pool.size == 0:
        out[censored] = np.nan
        return out
    idx = np.flatnonzero(censored)
    b = (obs.tau - idx).astype(np.float64)
    m, s, lo, hi = obs.m[idx], obs.s[idx], obs.lo[idx], obs.hi[idx]
    a = (b - m) / s
    low = (lo - m) / s
    upp = (hi - m) / s
    f_a = _frac(sorted_pool, a, "left")
    d = 1.0 - f_a
    up = np.where(hi >= obs.cap, 0.0, 1.0 - _frac(sorted_pool, upp, "right"))
    unknown = st[idx] == Status.UNKNOWN
    numer = np.where(unknown, np.maximum(_frac(sorted_pool, low, "left") - f_a, 0.0), 0.0) + up
    e = np.full(idx.shape, np.nan)
    ok = d > 0.0
    e[ok] = np.clip(numer[ok] / d[ok], 0.0, 1.0)
    out[idx] = e
    return out


class RedistributeACI(_ObservingACI):
    """VR: the update's ``miss`` is the mean of ``redistributed_misses`` under the current pool.

    A life with no row counted changes ``alpha_t`` not at all (the pool step after an observed
    failure still happens). With no censored row the terms are the exact indicators, ``miss`` is
    ``float(n_miss) / n`` as in v0.2, and VR equals V2L bit for bit.
    """

    def observe(self, obs: LifeObservation) -> None:
        terms = redistributed_misses(obs, np.fromiter(self._pool, dtype=np.float64))
        counted = ~np.isnan(terms)
        n_counted = int(counted.sum())
        miss = float(terms[counted].sum()) / n_counted if n_counted > 0 else None
        self._apply(miss, obs.labels)


def make_vr(
    calib: CalibPairs,
    *,
    seed: int,
    alpha: float = 0.10,
    gamma: float = 0.02,
    window: int = 500,
) -> RedistributeACI:
    """VR: the pool starts from V1's draw; censored rows count as their conditional expectation."""
    return RedistributeACI(
        calibration_scores(calib, seed=seed), alpha=alpha, gamma=gamma, window=window, seed=seed
    )


# ---------------------------------------------------------------- VP


class ProbeACI(_ObservingACI):
    """VP: V2L's update on probe lives only; a life that is not a probe changes nothing.

    A probe life is never replaced, so its labels are exact and the update is
    ``AdaptiveConformal.observe_life`` on them.
    """

    def observe(self, obs: LifeObservation) -> None:
        if obs.probe:
            self.observe_life(obs.labels)


def make_vp(
    calib: CalibPairs,
    *,
    seed: int,
    alpha: float = 0.10,
    gamma: float = 0.02,
    window: int = 500,
) -> ProbeACI:
    """VP: the pool starts from V1's draw; only probe lives update ``alpha_t`` and the pool."""
    return ProbeACI(
        calibration_scores(calib, seed=seed), alpha=alpha, gamma=gamma, window=window, seed=seed
    )


def probe_set(seed: int, order_index: int, n_lives: int, epsilon: float) -> frozenset[int]:
    """The probe lives of fleet order ``order_index``: life ``u`` is one iff
    ``default_rng([seed, order_index, u]).random() < epsilon`` (ADR 0001, section 4).

    ``epsilon`` must be in ``[0, 1]``: 0 gives no probes and 1 gives every life.
    """
    if not (isinstance(epsilon, int | float) and 0.0 <= epsilon <= 1.0):
        raise ValueError(f"epsilon must be in [0, 1], got {epsilon!r}")
    if seed < 0 or order_index < 0 or n_lives < 0:
        raise ValueError("seed, order_index and n_lives must be non-negative")
    return frozenset(
        u
        for u in range(n_lives)
        if np.random.default_rng([seed, order_index, u]).random() < epsilon
    )
