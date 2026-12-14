"""The seeded-order interval (ADR 0001, section 6): v0.2's t route, a seeded betting order."""

from __future__ import annotations

import math

import numpy as np
import pytest
from closed_loop_v2 import stats as v2
from hypothesis import given, settings
from hypothesis import strategies as st

from closed_loop_v3.stats import (
    mean_interval,
    mean_interval_in_order,
    paired_interval,
    paired_interval_in_order,
    seeded_order,
    t_interval,
)

ALPHA = 0.01
FAST = settings(max_examples=40, deadline=None)
unit_values = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)


def _wide(n: int, seed: int = 5) -> np.ndarray:
    """``n`` values in [0, 1] with enough spread and a mild tail, so that v0.2's t guard holds."""
    rng = np.random.default_rng(seed)
    return np.clip(rng.beta(2.0, 2.0, size=n), 0.0, 1.0)


def _skewed(n: int, seed: int = 5) -> np.ndarray:
    """Mostly 1.0 with a few low values: kurtosis above n / 50, so the guard fails."""
    rng = np.random.default_rng(seed)
    x = np.ones(n)
    x[rng.choice(n, size=max(2, n // 25), replace=False)] = rng.uniform(
        0.0, 0.5, size=max(2, n // 25)
    )
    return x


# ----------------------------------------------------------------------------- the order


def test_the_order_is_a_seeded_permutation() -> None:
    order = seeded_order(50, 123)
    assert sorted(order.tolist()) == list(range(50))
    assert np.array_equal(order, np.random.default_rng([123, 50]).permutation(50))
    assert np.array_equal(order, seeded_order(50, 123))  # the same every time
    assert not np.array_equal(order, seeded_order(50, 124))  # another seed, another order
    assert not np.array_equal(order, seeded_order(51, 123)[:50])  # n is part of the key
    assert seeded_order(0, 1).size == 0
    with pytest.raises(ValueError):
        seeded_order(-1, 1)


def test_the_order_is_not_the_sorted_order_v02_used() -> None:
    values = np.sort(_skewed(60))
    assert not np.array_equal(seeded_order(60, 7), np.arange(60))
    # v0.2 sorted the values and applied one fixed permutation: the order read differs
    assert not np.array_equal(values[seeded_order(60, 7)], values)


# ----------------------------------------------------------------------------- the t route


def test_the_t_route_is_v02s_interval_to_the_last_bit() -> None:
    x = _wide(150)
    assert v2.use_t(x)
    ours = mean_interval(x, lo=0.0, hi=1.0, alpha=ALPHA, seed=11)
    theirs = v2.mean_interval(x, lo=0.0, hi=1.0, alpha=ALPHA)
    assert ours == theirs and ours.method == "t"
    other = mean_interval(x, lo=0.0, hi=1.0, alpha=ALPHA, seed=12)
    assert other == ours  # the t route does not read the seed


def test_the_paired_t_route_is_v02s_interval() -> None:
    a, b = _wide(160, 1), _wide(160, 2)
    ours = paired_interval(a, b, lo=0.0, hi=1.0, alpha=ALPHA, seed=3)
    assert ours == v2.paired_interval(a, b, lo=0.0, hi=1.0, alpha=ALPHA)
    assert ours.method == "t"


def test_the_guard_decides_the_route() -> None:
    big = _wide(150)
    assert mean_interval(big, lo=0.0, hi=1.0, alpha=ALPHA, seed=1).method == "t"
    assert (
        mean_interval(big[:99], lo=0.0, hi=1.0, alpha=ALPHA, seed=1).method == "betting"
    )  # n < 100
    tail = _skewed(150)
    assert not v2.use_t(tail)
    assert mean_interval(tail, lo=0.0, hi=1.0, alpha=ALPHA, seed=1).method == "betting"
    flat = np.full(150, 0.4)
    assert mean_interval(flat, lo=0.0, hi=1.0, alpha=ALPHA, seed=1).method == "betting"


# ----------------------------------------------------------------------------- the betting route


def test_the_betting_route_reads_the_values_in_the_seeded_order() -> None:
    x = _skewed(80)
    assert not v2.use_t(x)
    got = mean_interval(x, lo=0.0, hi=1.0, alpha=ALPHA, seed=9)
    order = seeded_order(80, 9)
    assert got == mean_interval_in_order(x, lo=0.0, hi=1.0, alpha=ALPHA, order=order)
    lower, upper = v2.betting_interval(x[order], ALPHA)
    assert (got.low, got.high) == (lower, upper)
    assert got.estimate == pytest.approx(float(x.mean()))


def test_another_seed_reads_another_order_and_can_move_the_interval() -> None:
    x = _wide(60)  # n < 100: betting; spread across the range, so the order matters
    ends = {
        (iv.low, iv.high)
        for seed in range(12)
        for iv in [mean_interval(x, lo=0.0, hi=1.0, alpha=ALPHA, seed=seed)]
    }
    assert len(ends) > 1  # the order matters, so the seed is part of the registered method
    again = mean_interval(x, lo=0.0, hi=1.0, alpha=ALPHA, seed=4)
    assert again == mean_interval(x, lo=0.0, hi=1.0, alpha=ALPHA, seed=4)


def test_the_values_given_in_a_different_unit_order_are_a_different_input() -> None:
    """The order read is a permutation of the order GIVEN, so callers must pass unit-key order."""
    x = _skewed(70)
    flipped = x[::-1].copy()
    a = mean_interval(x, lo=0.0, hi=1.0, alpha=ALPHA, seed=2)
    b = mean_interval(flipped, lo=0.0, hi=1.0, alpha=ALPHA, seed=2)
    assert (a.low, a.high) != (b.low, b.high)


def test_the_paired_betting_route_moves_both_arms_with_one_permutation() -> None:
    rng = np.random.default_rng(3)
    a = np.clip(0.9 + rng.normal(0, 0.1, 60), 0, 1)
    b = np.clip(0.9 + rng.normal(0, 0.1, 60), 0, 1)
    got = paired_interval(a, b, lo=0.0, hi=1.0, alpha=ALPHA, seed=5)
    order = seeded_order(60, 5)
    assert got == paired_interval_in_order(a, b, lo=0.0, hi=1.0, alpha=ALPHA, order=order)
    assert got.method == "betting"
    assert got.estimate == pytest.approx(float((a - b).mean()))
    unit = np.clip(((a - b)[order] + 1.0) / 2.0, 0.0, 1.0)
    lower, upper = v2.betting_interval(unit, ALPHA)
    assert got.low == pytest.approx(-1.0 + lower * 2.0) and got.high == pytest.approx(
        -1.0 + upper * 2.0
    )


# ----------------------------------------------------------------------------- properties


@FAST
@given(c=unit_values, n=st.integers(min_value=1, max_value=120), seed=st.integers(0, 10**6))
def test_an_interval_on_constant_data_contains_the_constant(c: float, n: int, seed: int) -> None:
    iv = mean_interval([c] * n, lo=0.0, hi=1.0, alpha=ALPHA, seed=seed)
    assert iv.low <= c + 1e-12 and c - 1e-12 <= iv.high
    assert 0.0 <= iv.low and iv.high <= 1.0


@FAST
@given(
    c=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False),
    n=st.integers(min_value=1, max_value=120),
    seed=st.integers(0, 10**6),
)
def test_a_paired_interval_on_constant_differences_contains_them(
    c: float, n: int, seed: int
) -> None:
    a = np.full(n, max(c, 0.0))
    b = np.full(n, max(-c, 0.0))
    iv = paired_interval(a, b, lo=0.0, hi=1.0, alpha=ALPHA, seed=seed)
    assert iv.low <= c + 1e-12 and c - 1e-12 <= iv.high


@FAST
@given(
    x=st.lists(unit_values, min_size=2, max_size=60),
    seed=st.integers(0, 10**6),
)
def test_a_betting_interval_is_inside_the_range_and_not_empty_on_its_own_estimate(
    x: list[float], seed: int
) -> None:
    iv = mean_interval(x, lo=0.0, hi=1.0, alpha=ALPHA, seed=seed)
    assert 0.0 <= iv.low and iv.high <= 1.0
    assert iv.estimate == pytest.approx(sum(x) / len(x))
    assert iv.n == len(x) and iv.alpha == ALPHA


@FAST
@given(x=st.lists(unit_values, min_size=1, max_size=40), seed=st.integers(0, 10**6))
def test_the_interval_does_not_depend_on_anything_but_values_order_and_seed(
    x: list[float], seed: int
) -> None:
    a = mean_interval(x, lo=0.0, hi=1.0, alpha=ALPHA, seed=seed)
    b = mean_interval(list(x), lo=0.0, hi=1.0, alpha=ALPHA, seed=seed)
    assert a == b


# ----------------------------------------------------------------------------- inputs


@pytest.mark.parametrize("bad", [[0.5, 1.5], [-0.1, 0.5], [0.5, math.nan], [0.5, math.inf]])
def test_values_outside_the_range_or_not_finite_are_refused(bad: list[float]) -> None:
    with pytest.raises(ValueError):
        mean_interval(bad, lo=0.0, hi=1.0, alpha=ALPHA, seed=1)
    with pytest.raises(ValueError):
        paired_interval(bad, [0.5, 0.5], lo=0.0, hi=1.0, alpha=ALPHA, seed=1)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5, math.nan])
def test_alpha_must_be_inside_zero_one(alpha: float) -> None:
    with pytest.raises(ValueError):
        mean_interval([0.5, 0.6], lo=0.0, hi=1.0, alpha=alpha, seed=1)
    with pytest.raises(ValueError):
        t_interval([0.5, 0.6], lo=0.0, hi=1.0, alpha=alpha)


def test_bad_ranges_and_shapes_are_refused() -> None:
    with pytest.raises(ValueError):
        mean_interval([0.5], lo=1.0, hi=0.0, alpha=ALPHA, seed=1)
    with pytest.raises(ValueError):
        mean_interval([0.5], lo=0.0, hi=math.inf, alpha=ALPHA, seed=1)
    with pytest.raises(ValueError):
        mean_interval([[0.5, 0.5]], lo=0.0, hi=1.0, alpha=ALPHA, seed=1)
    with pytest.raises(ValueError, match="differ in length"):
        paired_interval([0.5, 0.5], [0.5], lo=0.0, hi=1.0, alpha=ALPHA, seed=1)
    with pytest.raises(ValueError, match="permutation"):
        mean_interval_in_order([0.1, 0.9, 0.5], lo=0.0, hi=1.0, alpha=ALPHA, order=[0, 0, 1])
    with pytest.raises(ValueError, match="permutation"):
        mean_interval_in_order([0.1, 0.9, 0.5], lo=0.0, hi=1.0, alpha=ALPHA, order=[0, 1])


def test_no_data_gives_the_whole_range() -> None:
    iv = mean_interval([], lo=0.0, hi=1.0, alpha=ALPHA, seed=1)
    assert (iv.low, iv.high, iv.n) == (0.0, 1.0, 0)
    pv = paired_interval([], [], lo=0.0, hi=1.0, alpha=ALPHA, seed=1)
    assert pv.n == 0 and pv.low <= -1.0 + 1e-12 and pv.high >= 1.0 - 1e-12


# ----------------------------------------------------------------------------- t_interval


def test_t_interval_is_the_plain_student_t_interval() -> None:
    x = np.array([0.90, 0.95, 0.92, 0.97, 0.94, 0.91, 0.96, 0.93, 0.95, 0.94])
    iv = t_interval(x, lo=0.0, hi=1.0, alpha=0.05)
    from scipy import stats as sp

    half = sp.t.ppf(0.975, 9) * x.std(ddof=1) / math.sqrt(10)
    assert iv.method == "t" and iv.n == 10
    assert iv.low == pytest.approx(x.mean() - half) and iv.high == pytest.approx(x.mean() + half)
    assert iv.estimate == pytest.approx(x.mean())


def test_t_interval_with_too_little_data_is_the_whole_range() -> None:
    assert (
        t_interval([], lo=0.0, hi=1.0, alpha=0.05).low,
        t_interval([], lo=0.0, hi=1.0, alpha=0.05).high,
    ) == (0.0, 1.0)
    one = t_interval([0.4], lo=0.0, hi=1.0, alpha=0.05)
    assert (one.low, one.high, one.estimate, one.n) == (0.0, 1.0, 0.4, 1)


def test_t_interval_is_clipped_to_the_range() -> None:
    iv = t_interval([0.0, 0.0, 1.0, 0.0], lo=0.0, hi=1.0, alpha=0.05)
    assert iv.low >= 0.0 and iv.high <= 1.0
