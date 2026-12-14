"""VO, VR, VP and ``probe_set`` (ADR 0001, section 4): hand cases, oracles and equalities."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from _core_fixtures import INF, Stub3, life, random_fleet, runs_identical
from closed_loop_v2.conformal import (
    AdaptiveConformal,
    LifeLabels,
    Quantiles,
    Status,
    fit_v1,
    life_labels,
    make_v2l,
)
from closed_loop_v2.estimator import Prediction
from closed_loop_v2.policy import BoundRule
from closed_loop_v2.replay import replay
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from closed_loop_v3 import __version__
from closed_loop_v3.methods import (
    OracleACI,
    ProbeACI,
    RedistributeACI,
    make_vo,
    make_vp,
    make_vr,
    probe_set,
    redistributed_misses,
)
from closed_loop_v3.observation import LifeObservation
from closed_loop_v3.replay import replay3

NAN = math.nan
POOL5 = [-2.0, -1.0, 0.0, 1.0, 2.0]
SETTINGS = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def replaced_obs(m, s, lo, hi, *, cap: float = INF, probe: bool = False) -> LifeObservation:
    """A replaced life over rows ``0..len(m)-1`` (``tau = len(m) - 1``) with v0.2's labels."""
    m_a = np.asarray(m, dtype=np.float64)
    n = m_a.size
    s_a = np.broadcast_to(np.asarray(s, dtype=np.float64), m_a.shape).copy()
    lo_a, hi_a = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    labels = life_labels(np.zeros(n), Prediction(m_a, s_a), lo_a, hi_a, replaced_at=n - 1, cap=cap)
    truth = np.zeros(n, dtype=np.int8)  # not read by VR
    return LifeObservation(0, "replaced", n - 1, probe, labels, truth, m_a, s_a, lo_a, hi_a, cap)


def failure_obs(rul, m, s, lo, hi, *, cap: float = INF, probe: bool = False) -> LifeObservation:
    """An observed failure: every label exact, scores set."""
    r = np.asarray(rul, dtype=np.float64)
    m_a = np.asarray(m, dtype=np.float64)
    s_a = np.broadcast_to(np.asarray(s, dtype=np.float64), m_a.shape).copy()
    lo_a, hi_a = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    labels = life_labels(r, Prediction(m_a, s_a), lo_a, hi_a, cap=cap)
    return LifeObservation(
        0, "failed", m_a.size - 1, probe, labels, labels.status.copy(), m_a, s_a, lo_a, hi_a, cap
    )


def row(m: float, s: float, lo: float, hi: float, cap: float = INF) -> LifeObservation:
    """One-row replaced life (``tau = 0``, so ``b = 0``)."""
    return replaced_obs([m], [s], [lo], [hi], cap=cap)


# ----------------------------------------------------------------------------- VR, hand cases


@pytest.mark.parametrize(
    ("args", "status", "expected"),
    [
        # b = 0, m = 0, s = 1, pool -2..2 (five scores), so a = 0, F_lt(0) = 2/5, d = 3/5
        # UNKNOWN: [F_lt(l) - F_lt(a)] / d = (3/5 - 2/5) / (3/5); F_lt is strict at the tie l = 1
        ((0, 1, 1.0, 2.0), Status.UNKNOWN, 1 / 3),
        # UNKNOWN with mass above hi = 1.5: up = 1 - F_le(1.5) = 1/5, so (1/5 + 1/5) / (3/5)
        ((0, 1, 1.0, 1.5), Status.UNKNOWN, 2 / 3),
        # F_le is inclusive at the tie u = 1: up = 1 - 4/5, F_lt(0.5) = 3/5: (1/5 + 1/5) / (3/5)
        ((0, 1, 0.5, 1.0), Status.UNKNOWN, 2 / 3),
        # LOWER_HIT: only the upper miss, up / d = (1/5) / (3/5)
        ((0, 1, -1.0, 1.5), Status.LOWER_HIT, 1 / 3),
        # hi >= cap: the capped truth cannot exceed the cap, so up = 0 (hi equal to cap counts)
        ((0, 1, -1.0, 1.5, 1.5), Status.LOWER_HIT, 0.0),
        ((0, 1, 1.0, 1.5, 1.5), Status.UNKNOWN, 1 / 3),
        # an infinite upper bound: no mass above it
        ((0, 1, 1.0, INF), Status.UNKNOWN, 1 / 3),
        ((0, 1, -INF, INF), Status.LOWER_HIT, 0.0),
        # a censoring point at the largest pool score still leaves d = 1/5 (the tie counts as at
        # or above): m = -2 gives a = 2, l = 3, u = 5; everything at or above a is below l
        ((-2, 1, 1.0, 3.0), Status.UNKNOWN, 1.0),
        # scale: s = 2, m = 1 gives a = -0.5 (F_lt = 2/5, d = 3/5), l = 0 (F_lt = 2/5) and u = 1
        # (F_le = 4/5, up = 1/5): (0 + 1/5) / (3/5)
        ((1, 2, 1.0, 3.0), Status.UNKNOWN, 1 / 3),
        # exact rows
        ((0, 1, -3.0, -1.0), Status.MISS, 1.0),  # b = 0 above hi = -1: a certain miss
    ],
)
def test_vr_term_by_hand(args, status, expected) -> None:
    obs = row(*args)
    assert obs.labels.status[0] == status
    got = redistributed_misses(obs, POOL5)
    assert got.shape == (1,)
    assert got[0] == pytest.approx(expected, abs=1e-15)


def test_vr_row_is_left_out_when_no_pool_score_reaches_the_censoring_point() -> None:
    # a = (0 + 5) / 1 = 5 is above every pool score: d = 0, so the row is dropped (NaN)
    obs = row(-5, 1, 1.0, 3.0)
    assert obs.labels.status[0] == Status.UNKNOWN
    assert np.isnan(redistributed_misses(obs, POOL5)[0])
    # an empty pool leaves every censored row out, and keeps the exact ones
    both = replaced_obs([0.0, 0.0], 1.0, [3.0, -3.0], [4.0, -1.0])
    np.testing.assert_array_equal(np.isnan(redistributed_misses(both, [])), [True, False])


def test_vr_uses_b_equal_tau_minus_i_and_the_scale_row_by_row() -> None:
    # tau = 2: b = 2, 1, 0. In standardised terms a = (2, 1, 0) and l = (2.5, 1.5, 0.5), u large.
    # pool -2..2: row 0: d = 1 - 4/5, [F_lt(2.5) - F_lt(2)] = 1/5 -> 1; row 1: d = 1 - 3/5,
    # [4/5 - 3/5] -> 1/2; row 2: d = 1 - 2/5, [3/5 - 2/5] -> 1/3
    plain = replaced_obs([0, 0, 0], 1.0, [2.5, 1.5, 0.5], [10, 10, 10])
    assert list(plain.labels.status) == [Status.UNKNOWN] * 3
    want = [1.0, 0.5, 1 / 3]
    np.testing.assert_allclose(redistributed_misses(plain, POOL5), want, atol=1e-15)
    # the same standardised row values with other m and s: m = b - a s, lo = m + s l
    scaled = replaced_obs([-2, -1, 0], 2.0, [3.0, 2.0, 1.0], [100, 100, 100])
    np.testing.assert_allclose(redistributed_misses(scaled, POOL5), want, atol=1e-15)


def test_vr_exact_rows_after_the_cap_and_a_censored_row() -> None:
    # cap 1, tau = 2: rows 0 and 1 have b >= cap, exact: HIT if lo <= 1 <= hi else MISS
    obs = replaced_obs([0, 0, 0], 1.0, [0.5, 0.0, 1.0], [1.0, 0.5, 1.0], cap=1.0)
    assert list(obs.labels.status) == [Status.HIT, Status.MISS, Status.UNKNOWN]
    # row 2: b = 0, a = 0, l = 1, hi = cap so up = 0: (3/5 - 2/5) / (3/5)
    np.testing.assert_allclose(redistributed_misses(obs, POOL5), [0.0, 1.0, 1 / 3], atol=1e-15)


def test_vr_clips_a_term_that_float_error_pushes_above_one() -> None:
    n, x, c = 9, 1, 3
    unclipped = (max(c / n - x / n, 0.0) + (1.0 - c / n)) / (1.0 - x / n)
    assert unclipped > 1.0  # the arithmetic of section 4 alone gives 1.0000000000000002
    pool = np.arange(n) + 0.5  # F_lt(a) = 1/9 at a = 1, F_lt(l) = F_le(u) = 3/9 at l = u = 3
    obs = row(-1.0, 1.0, 2.0, 2.0)
    assert obs.labels.status[0] == Status.UNKNOWN
    assert redistributed_misses(obs, pool)[0] == 1.0


def test_vr_input_checks() -> None:
    obs = row(0, 1, 1.0, 2.0)
    bad = LifeObservation(
        0, "replaced", 3, False, obs.labels, obs.truth_status, obs.m, obs.s, obs.lo, obs.hi, INF
    )
    with pytest.raises(ValueError, match="rows 0..tau"):
        redistributed_misses(bad, POOL5)


# ----------------------------------------------------------------------------- VR, the update


def test_vr_update_by_hand_and_against_v2l() -> None:
    obs = replaced_obs([0, 0, 0], 1.0, [2.5, 1.5, 0.5], [10, 10, 10])
    vr = RedistributeACI(POOL5, alpha=0.1, gamma=0.5, window=10, seed=0)
    v2l = AdaptiveConformal(POOL5, alpha=0.1, gamma=0.5, window=10, rule="naive", seed=0)
    vr.observe(obs)
    v2l.observe_life(obs.labels)
    miss = (1.0 + 0.5 + 1 / 3) / 3
    assert vr.alpha_t == pytest.approx(0.1 + 0.5 * (0.1 - miss), abs=1e-15)
    assert v2l.alpha_t == pytest.approx(0.1 + 0.5 * 0.1, abs=1e-15)  # all unknown count as hits
    assert vr.pool == tuple(POOL5)  # a replaced life adds nothing to the pool


def test_vr_drops_rows_from_the_mean_not_just_from_the_sum() -> None:
    # row 0 (b = 1): a = 6 above the pool, dropped; row 1 (b = 0): MISS. miss = 1, not 1/2.
    obs = replaced_obs([-5.0, 0.0], 1.0, [2.0, -3.0], [3.0, -1.0])
    assert list(obs.labels.status) == [Status.UNKNOWN, Status.MISS]
    vr = RedistributeACI(POOL5, alpha=0.1, gamma=0.5, window=10, seed=0)
    vr.observe(obs)
    assert vr.alpha_t == pytest.approx(0.1 + 0.5 * (0.1 - 1.0), abs=1e-15)


def test_vr_changes_nothing_when_no_row_is_counted() -> None:
    obs = row(-5, 1, 1.0, 3.0)  # its only row is dropped
    vr = RedistributeACI(POOL5, alpha=0.1, gamma=0.5, window=10, seed=0)
    vr.observe(obs)
    assert vr.alpha_t == 0.1 and vr.pool == tuple(POOL5)


def test_vr_reads_the_pool_as_it_stands() -> None:
    obs = row(0, 1, 1.0, 2.0)
    a = RedistributeACI(POOL5, alpha=0.1, gamma=1.0, window=10, seed=0)
    b = RedistributeACI([-2.0, -1.0, 0.0, 0.5, 5.0], alpha=0.1, gamma=1.0, window=10, seed=0)
    a.observe(obs)
    b.observe(obs)
    # b's pool: d = 3/5 (0, 0.5 and 5 are at or above a = 0), F_lt(1) = 4/5, up = 1 - F_le(2) = 1/5:
    # (4/5 - 2/5 + 1/5) / (3/5) = 1
    assert a.alpha_t == pytest.approx(0.1 + 1.0 * (0.1 - 1 / 3), abs=1e-15)
    assert b.alpha_t == pytest.approx(0.1 + 1.0 * (0.1 - 1.0), abs=1e-15)


def test_vr_on_an_observed_failure_is_v2l_bit_for_bit_including_the_pool_draw() -> None:
    rng = np.random.default_rng(1)
    pool = rng.normal(size=12)
    vr = RedistributeACI(pool, alpha=0.1, gamma=0.3, window=6, seed=4)
    v2l = AdaptiveConformal(pool, alpha=0.1, gamma=0.3, window=6, rule="naive", seed=4)
    for _ in range(10):
        n = int(rng.integers(1, 9))
        m = np.arange(n - 1, -1, -1) + rng.normal(0.0, 2.0, size=n)
        obs = failure_obs(np.arange(n - 1, -1, -1), m, 1.5, m - 2.0, m + 2.0)
        vr.observe(obs)
        v2l.observe_life(obs.labels)
        assert vr.alpha_t == v2l.alpha_t and vr.pool == v2l.pool
    assert vr.alpha_t != 0.1 and len(vr.pool) == 6


def test_an_observed_failure_without_scores_is_refused() -> None:
    obs = failure_obs([1.0, 0.0], [1.0, 0.0], 1.0, [0.0, -1.0], [2.0, 1.0])
    stripped = LifeObservation(
        0, "failed", 1, True, LifeLabels(obs.labels.status, True, None), obs.truth_status,
        obs.m, obs.s, obs.lo, obs.hi, INF,
    )  # fmt: skip
    for arm in (
        RedistributeACI(POOL5, seed=0),
        OracleACI(POOL5, seed=0),
        ProbeACI(POOL5, seed=0),
    ):
        with pytest.raises(ValueError, match="scores"):
            arm.observe(stripped)


# ----------------------------------------------------------------------------- VR, oracles


def _random_replaced(rng: np.random.Generator, ties: bool):
    n = int(rng.integers(1, 13))
    m = rng.normal(0.0, 6.0, size=n)
    s = rng.uniform(0.5, 5.0, size=n)
    ql = float(rng.choice([-INF, -2.0, -1.0, -0.4, 0.0, 0.5, 2.0, INF]))
    qh = max(ql, float(rng.choice([-1.0, 0.0, 0.7, 1.5, 3.0, INF])))
    lo, hi = m + s * ql, m + s * qh
    cap = float(rng.choice([INF, 3.0, 8.0, 20.0]))
    if math.isfinite(cap):
        lo, hi = np.minimum(lo, cap), np.minimum(hi, cap)
    pool = rng.normal(0.0, 1.5, size=int(rng.integers(1, 40)))
    if ties:
        pool = np.round(pool * 2) / 2
    return replaced_obs(m, s, lo, hi, cap=cap), pool


def _oracle_terms(obs: LifeObservation, pool: np.ndarray) -> np.ndarray:
    """VR's terms by direct counting: the share of the pool scores at or above the censoring point
    that fall outside the interval (only the part of the interval the truth can reach)."""
    out = np.empty(obs.tau + 1)
    for i in range(obs.tau + 1):
        stt = obs.labels.status[i]
        if stt == Status.HIT:
            out[i] = 0.0
        elif stt == Status.MISS:
            out[i] = 1.0
        else:
            a = (obs.tau - i - obs.m[i]) / obs.s[i]
            lo_s = (obs.lo[i] - obs.m[i]) / obs.s[i]
            hi_s = (obs.hi[i] - obs.m[i]) / obs.s[i]
            cond = pool[pool >= a]
            if cond.size == 0:
                out[i] = NAN
                continue
            above = (cond > hi_s) if obs.hi[i] < obs.cap else np.zeros(cond.size, dtype=bool)
            below = (cond < lo_s) if stt == Status.UNKNOWN else np.zeros(cond.size, dtype=bool)
            out[i] = float(np.mean(above | below))
    return out


@SETTINGS
@given(seed=st.integers(0, 10**6), ties=st.booleans())
def test_vr_terms_equal_a_direct_count_over_the_pool(seed: int, ties: bool) -> None:
    obs, pool = _random_replaced(np.random.default_rng(seed), ties)
    got = redistributed_misses(obs, pool)
    want = _oracle_terms(obs, pool)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_allclose(got[~np.isnan(got)], want[~np.isnan(want)], atol=1e-12, rtol=0)


@SETTINGS
@given(seed=st.integers(0, 10**6), ties=st.booleans())
def test_vr_miss_is_a_rate_between_v2l_and_the_pessimistic_value(seed: int, ties: bool) -> None:
    obs, pool = _random_replaced(np.random.default_rng(seed), ties)
    terms = redistributed_misses(obs, pool)
    ok = ~np.isnan(terms)
    assert np.all((terms[ok] >= 0.0) & (terms[ok] <= 1.0))
    st_ = obs.labels.status
    assert np.all(terms[st_ == Status.HIT] == 0.0) and np.all(terms[st_ == Status.MISS] == 1.0)
    if ok.all():
        vr_miss = float(terms.mean())
        v2l_miss = float((st_ == Status.MISS).mean())  # unknown and lower-hit rows count as hits
        pessimistic = float(((st_ == Status.MISS) | (st_ >= Status.LOWER_HIT)).mean())
        assert 0.0 <= vr_miss <= 1.0
        assert v2l_miss - 1e-12 <= vr_miss <= pessimistic + 1e-12
    vr = RedistributeACI(pool, alpha=0.1, gamma=0.1, window=100, seed=0)
    vr.observe(obs)
    expected = 0.1 + 0.1 * (0.1 - float(terms[ok].mean())) if ok.any() else 0.1
    assert vr.alpha_t == pytest.approx(expected, abs=1e-14)


@SETTINGS
@given(seed=st.integers(0, 10**6))
def test_vr_with_every_row_exact_equals_v2l(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 15))
    rul = np.arange(n - 1, -1, -1, dtype=np.float64)
    m = rul + rng.normal(0.0, 3.0, size=n)
    s = rng.uniform(1.0, 4.0, size=n)
    obs = failure_obs(rul, m, s, m - 2.5 * s, m + 2.5 * s)
    pool = rng.normal(size=int(rng.integers(1, 30)))
    vr = RedistributeACI(pool, alpha=0.1, gamma=0.25, window=20, seed=9)
    v2l = AdaptiveConformal(pool, alpha=0.1, gamma=0.25, window=20, rule="naive", seed=9)
    vr.observe(obs)
    v2l.observe_life(obs.labels)
    assert vr.alpha_t == v2l.alpha_t and vr.pool == v2l.pool


# ----------------------------------------------------------------------------- VO


def test_vo_in_the_closed_loop_by_hand() -> None:
    # 21 scores from -2 to 2, alpha 0.1, gamma 0.5: alpha_t / 2 = 0.05 gives index floor(22 * 0.05)
    # = 1 and ceil(22 * 0.95) = 21, so the quantiles are the extremes -2 and 2 (bounds m -/+ 2).
    pool = np.linspace(-2.0, 2.0, 21)
    lives = [life([5, 5, 4, 4, 2], s=1.0)]
    vo = OracleACI(pool, alpha=0.1, gamma=0.5, window=50, seed=0)
    v2l = AdaptiveConformal(pool, alpha=0.1, gamma=0.5, window=50, rule="naive", seed=0)
    assert vo.quantiles() == Quantiles(-2.0, 2.0)
    run = replay3(lives, vo, BoundRule(1.0), k=1, order=[0])
    replay(lives, v2l, BoundRule(1.0), k=1, order=[0])
    # life 0: rows 0..4 true remaining life 4, 3, 2, 1, 0; bounds [3, 7], [3, 7], [2, 6], [2, 6],
    # [0, 4]; lo <= 1 first at row 4 (replaced there, tau = 4).
    assert run.lives[0].end == "replaced" and run.lives[0].tau == 4
    np.testing.assert_array_equal(run.lives[0].lo, [3, 3, 2, 2, 0])
    # truth: HIT, HIT, HIT, MISS (1 below 2), HIT -> true miss rate 1/5
    assert vo.alpha_t == pytest.approx(0.1 + 0.5 * (0.1 - 0.2), abs=1e-15)
    # V2L sees b = 4, 3, 2, 1, 0 inside [3, 7], [3, 7], [2, 6], below 2, in [0, 4]: no known miss
    assert v2l.alpha_t == pytest.approx(0.1 + 0.5 * 0.1, abs=1e-15)
    # alpha_t / 2 = 0.025: floor(22 * 0.025) = 0 and ceil(22 * 0.975) = 22 > 21: both infinite
    assert vo.quantiles() == Quantiles(-INF, INF)


def test_vo_feeds_the_truth_status_not_the_labels() -> None:
    obs = replaced_obs([0, 0, 0], 1.0, [2.5, 1.5, 0.5], [10, 10, 10])
    forced = LifeObservation(
        0, "replaced", 2, False, obs.labels, np.array([1, 1, 0], dtype=np.int8),
        obs.m, obs.s, obs.lo, obs.hi, INF,
    )  # fmt: skip
    vo = OracleACI(POOL5, alpha=0.1, gamma=0.5, window=10, seed=0)
    vo.observe(forced)
    assert vo.alpha_t == pytest.approx(0.1 + 0.5 * (0.1 - 2 / 3), abs=1e-15)


def test_vo_adds_the_failure_score_like_v2l() -> None:
    obs = failure_obs([2.0, 1.0, 0.0], [2.5, 0.5, 1.0], 1.0, [1.0, 0.0, 0.0], [4.0, 2.0, 3.0])
    vo = OracleACI(POOL5, alpha=0.1, gamma=0.1, window=10, seed=3)
    v2l = AdaptiveConformal(POOL5, alpha=0.1, gamma=0.1, window=10, rule="naive", seed=3)
    vo.observe(obs)
    v2l.observe_life(obs.labels)  # an observed failure: truth_status equals the labels
    assert vo.alpha_t == v2l.alpha_t and vo.pool == v2l.pool and len(vo.pool) == 6


# ----------------------------------------------------------------------------- the open loop


@pytest.mark.parametrize("seed", range(6))
def test_vo_vr_and_v2l_are_one_method_in_the_open_loop(seed: int) -> None:
    rng = np.random.default_rng(700 + seed)
    calib = random_fleet(rng, 14)
    lives = random_fleet(rng, 18, max_len=30, cap=int(rng.choice([6, 9999])))
    order = rng.permutation(len(lives))
    kw = {"seed": seed, "alpha": 0.1, "gamma": 0.2, "window": 30}
    v2l = make_v2l(calib, **kw)
    arms = [make_vo(calib, **kw), make_vr(calib, **kw)]
    want = replay(lives, v2l, None, k=4, order=order)
    for arm in arms:
        got = replay3(lives, arm, None, k=4, order=order)
        assert runs_identical(got, want)
        assert arm.alpha_t == v2l.alpha_t and arm.pool == v2l.pool
    assert v2l.alpha_t != 0.1 and len(v2l.pool) == 30


@SETTINGS
@given(
    seed=st.integers(0, 10**6),
    k=st.integers(1, 6),
    gamma=st.sampled_from([0.0, 0.02, 0.5, 3.0]),
    window=st.sampled_from([1, 3, 40]),
    n_calib=st.integers(1, 12),
)
def test_open_loop_equality_over_random_fleets(
    seed: int, k: int, gamma: float, window: int, n_calib: int
) -> None:
    rng = np.random.default_rng(seed)
    calib = random_fleet(rng, n_calib)
    lives = random_fleet(rng, int(rng.integers(1, 15)))
    order = rng.permutation(len(lives))
    kw = {"seed": seed, "alpha": 0.1, "gamma": gamma, "window": window}
    v2l = make_v2l(calib, **kw)
    want = replay(lives, v2l, None, k=k, order=order)
    for factory in (make_vo, make_vr):
        arm = factory(calib, **kw)
        got = replay3(lives, arm, None, k=k, order=order)
        assert runs_identical(got, want)
        assert arm.alpha_t == v2l.alpha_t and arm.pool == v2l.pool


def test_the_arms_start_from_v2ls_pool_and_v1s_quantiles() -> None:
    calib = random_fleet(np.random.default_rng(1), 20)
    v1 = fit_v1(calib, alpha=0.1, seed=5)
    v2l = make_v2l(calib, seed=5)
    for factory in (make_vo, make_vr, make_vp):
        arm = factory(calib, seed=5)
        assert arm.pool == v2l.pool and arm.alpha_t == 0.1
        assert arm.quantiles() == v1.quantiles()
        assert (arm.alpha, arm.gamma, arm.window) == (0.1, 0.02, 500)
    custom = make_vr(calib, seed=5, alpha=0.2, gamma=0.05, window=7)
    assert (custom.alpha, custom.gamma, custom.window) == (0.2, 0.05, 7) and len(custom.pool) == 7


def test_the_closed_loop_moves_vo_and_vr_apart_from_v2l() -> None:
    """In a replacement loop with real censoring the three differ (a sanity check on the tests
    above: equality in the open loop is not vacuous)."""
    rng = np.random.default_rng(12)
    calib = random_fleet(rng, 20)
    lives = random_fleet(rng, 30)
    order = rng.permutation(30)
    out = {}
    for name, factory in (("v2l", make_v2l), ("vo", make_vo), ("vr", make_vr)):
        arm = factory(calib, seed=1, gamma=0.1)
        if name == "v2l":
            replay(lives, arm, BoundRule(3.0), k=4, order=order)
        else:
            replay3(lives, arm, BoundRule(3.0), k=4, order=order)
        out[name] = arm.alpha_t
    assert len(set(out.values())) == 3


# ----------------------------------------------------------------------------- VP


def _failure_pair(probe: bool, seed: int = 0) -> LifeObservation:
    rng = np.random.default_rng(seed)
    n = 6
    rul = np.arange(n - 1, -1, -1, dtype=np.float64)
    m = rul + rng.normal(0.0, 2.0, size=n)
    return failure_obs(rul, m, 1.5, m - 3.0, m + 3.0, probe=probe)


def test_vp_ignores_a_life_that_is_not_a_probe() -> None:
    vp = ProbeACI(POOL5, alpha=0.1, gamma=0.5, window=10, seed=2)
    for i in range(4):
        vp.observe(_failure_pair(False, seed=i))  # a failure, with scores, but not a probe
    vp.observe(replaced_obs([0.0], 1.0, [1.0], [2.0]))
    assert vp.alpha_t == 0.1 and vp.pool == tuple(POOL5)
    # and it did not advance the random stream: the next probe draws as a fresh V2L would
    v2l = AdaptiveConformal(POOL5, alpha=0.1, gamma=0.5, window=10, rule="naive", seed=2)
    probe = _failure_pair(True, seed=9)
    vp.observe(probe)
    v2l.observe_life(probe.labels)
    assert vp.alpha_t == v2l.alpha_t != 0.1 and vp.pool == v2l.pool and len(vp.pool) == 6


def test_vp_on_probe_lives_is_v2l_on_the_same_labels() -> None:
    vp = ProbeACI(POOL5, alpha=0.1, gamma=0.3, window=4, seed=1)
    v2l = AdaptiveConformal(POOL5, alpha=0.1, gamma=0.3, window=4, rule="naive", seed=1)
    for i in range(8):
        obs = _failure_pair(True, seed=i)
        vp.observe(obs)
        v2l.observe_life(obs.labels)
        assert vp.alpha_t == v2l.alpha_t and vp.pool == v2l.pool


class _Shadowed:
    """Runs VP beside a V2L fed only the probe lives, and checks them after every life."""

    def __init__(self, vp: ProbeACI, shadow: AdaptiveConformal) -> None:
        self.vp, self.shadow = vp, shadow
        self.n_probe = self.n_other = 0

    def quantiles(self) -> Quantiles:
        assert self.vp.quantiles() == self.shadow.quantiles()
        return self.vp.quantiles()

    def observe(self, obs: LifeObservation) -> None:
        self.vp.observe(obs)
        if obs.probe:
            self.shadow.observe_life(obs.labels)
            self.n_probe += 1
        else:
            self.n_other += 1
        assert self.vp.alpha_t == self.shadow.alpha_t and self.vp.pool == self.shadow.pool


@pytest.mark.parametrize("seed", range(5))
def test_vp_in_a_replay_learns_from_probe_lives_only(seed: int) -> None:
    rng = np.random.default_rng(900 + seed)
    calib = random_fleet(rng, 16)
    lives = random_fleet(rng, 40, max_len=30)
    kw = {"seed": seed, "alpha": 0.1, "gamma": 0.3, "window": 20}
    vp = make_vp(calib, **kw)
    wrapper = _Shadowed(vp, make_v2l(calib, **kw))
    probes = probe_set(seed, 0, len(lives), 0.25)
    run = replay3(lives, wrapper, BoundRule(3.0), k=5, order=rng.permutation(40), probes=probes)
    assert wrapper.n_probe == len(probes) > 0 and wrapper.n_other == 40 - len(probes)
    assert vp.alpha_t != 0.1
    assert all(run.lives[u].end == "failed" for u in probes)


def test_vp_without_probes_stays_at_v1() -> None:
    rng = np.random.default_rng(3)
    calib = random_fleet(rng, 20)
    lives = random_fleet(rng, 25)
    vp = make_vp(calib, seed=2)
    start = vp.quantiles()
    replay3(lives, vp, BoundRule(3.0), k=4, order=rng.permutation(25))
    assert vp.alpha_t == 0.1 and vp.quantiles() == start == fit_v1(calib, seed=2).q


def test_vp_with_every_life_a_probe_is_v2l_in_the_open_loop() -> None:
    rng = np.random.default_rng(6)
    calib = random_fleet(rng, 15)
    lives = random_fleet(rng, 22)
    order = rng.permutation(22)
    kw = {"seed": 4, "alpha": 0.1, "gamma": 0.2, "window": 25}
    v2l = make_v2l(calib, **kw)
    want = replay(lives, v2l, None, k=3, order=order)
    vp = make_vp(calib, **kw)
    got = replay3(lives, vp, BoundRule(4.0), k=3, order=order, probes=range(22))
    assert runs_identical(got, want)
    assert vp.alpha_t == v2l.alpha_t and vp.pool == v2l.pool


# ----------------------------------------------------------------------------- probe_set


def test_probe_set_follows_its_definition() -> None:
    got = probe_set(17, 3, 200, 0.1)
    for u in range(200):
        assert (u in got) == (np.random.default_rng([17, 3, u]).random() < 0.1)
    assert isinstance(got, frozenset) and got <= set(range(200)) and 0 < len(got) < 60


def test_probe_set_is_deterministic_and_nests_in_epsilon() -> None:
    assert probe_set(5, 1, 300, 0.2) == probe_set(5, 1, 300, 0.2)
    small, large = probe_set(5, 1, 300, 0.05), probe_set(5, 1, 300, 0.2)
    assert small < large  # the same draws, a larger threshold
    assert probe_set(5, 1, 0, 0.5) == frozenset()
    assert probe_set(5, 1, 300, 0.0) == frozenset()
    assert probe_set(5, 1, 300, 1.0) == frozenset(range(300))
    assert probe_set(2**63 + 5, 1, 50, 0.5) == probe_set(2**63 + 5, 1, 50, 0.5)  # 64-bit seeds


def test_probe_sets_differ_across_orders_and_seeds_and_overlap_like_independent_draws() -> None:
    n, eps = 6000, 0.2
    a, b, c = probe_set(1, 0, n, eps), probe_set(1, 1, n, eps), probe_set(2, 0, n, eps)
    assert a != b and a != c
    # independent draws: the overlap is about eps^2 n = 240 (sd about 14), not eps n = 1200
    assert 150 < len(a & b) < 330 and 150 < len(a & c) < 330
    # a life's draw does not depend on the fleet size: a prefix of the larger set is the smaller
    assert probe_set(1, 0, 1000, eps) == frozenset(u for u in a if u < 1000)


def test_probe_set_rate_is_near_epsilon() -> None:
    n = 8000
    for eps in (0.05, 0.3):
        rate = len(probe_set(11, 4, n, eps)) / n
        assert abs(rate - eps) < 0.02, (eps, rate)  # sd is at most 0.006


def test_probe_set_for_the_registered_fleet_size_is_fast_enough() -> None:
    t0 = time.perf_counter()
    for j in range(20):
        probe_set(1, j, 373, 0.05)
    assert time.perf_counter() - t0 < 30.0  # 7,460 generator constructions


# ----------------------------------------------------------------------------- inputs


def test_input_checks() -> None:
    for eps in (-0.01, 1.01, NAN, INF):
        with pytest.raises(ValueError, match="epsilon"):
            probe_set(1, 0, 10, eps)
    with pytest.raises(ValueError, match="epsilon"):
        probe_set(1, 0, 10, "0.5")  # type: ignore[arg-type]
    for args in ((-1, 0, 10), (1, -1, 10), (1, 0, -1)):
        with pytest.raises(ValueError, match="non-negative"):
            probe_set(*args, 0.5)
    calib = random_fleet(np.random.default_rng(0), 5)
    for factory in (make_vo, make_vr, make_vp):
        with pytest.raises(ValueError, match="calibration unit"):
            factory([], seed=0)
        with pytest.raises(ValueError, match="alpha"):
            factory(calib, seed=0, alpha=0.0)
        with pytest.raises(ValueError, match="gamma"):
            factory(calib, seed=0, gamma=-0.1)
        with pytest.raises(ValueError, match="window"):
            factory(calib, seed=0, window=0)
    bad = [(life([1.0, 2.0])[0], Prediction(np.zeros(3), np.ones(3)))]
    with pytest.raises(ValueError, match="predictions"):
        make_vr(bad, seed=0)


def test_the_package_version() -> None:
    assert __version__ == "0.3.0"


def test_method3_is_structural() -> None:
    """Any object with ``quantiles`` and ``observe`` runs under replay3 (no adapter needed)."""
    stub = Stub3()
    run = replay3([life([3.0, 2.0, 1.0])], stub, None, k=1, order=[0])
    assert len(run.lives) == 1 and len(stub.calls) == 1
