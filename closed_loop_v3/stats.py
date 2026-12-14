"""The seeded-order interval (docs/adr/0001-design.md, section 6).

v0.3 uses v0.2's rule with one change. A Student-t interval is used when v0.2's guard holds
(``closed_loop_v2.stats.use_t``: at least 100 values, some spread, kurtosis at most ``n / 50``), and
its arithmetic is v0.2's own: the t route calls ``closed_loop_v2.stats.mean_interval`` or
``paired_interval``, so it is v0.2's interval to the last bit. Otherwise the fixed-sample betting
interval (``closed_loop_v2.stats.betting_interval``) is used, but it reads its values in a random
order drawn from the registered ``interval-order`` seed: the values are taken in the order given
(callers pass unit-key order: subset, then unit number), then permuted by
``default_rng([seed, n]).permutation(n)``. v0.2 sorted the values and applied one fixed permutation
(its ``canonical_order``); the betting argument is exact for an order drawn at random independently
of the values, and a seeded draw made after the pre-registration is such an order, which a fixed
arrangement of the sorted values is not (ADR 0004 of v0.2, section 3).

For paired data the same permutation moves both arms, so pairs stay together; the betting interval
reads the differences.

``mean_interval_in_order`` and ``paired_interval_in_order`` take the permutation as an argument, so
that a test can force v0.2's order and compare. The estimate of a betting interval is the mean of
the values in the order read, as v0.2's is.

``t_interval`` is the plain Student-t interval with no guard, for the ten block means of
``blocks.py``, where the ADR registers a t interval whatever the size.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from closed_loop_v2 import stats as v2
from closed_loop_v2.stats import Interval, betting_interval, use_t
from numpy.typing import NDArray

__all__ = [
    "Interval",
    "mean_interval",
    "mean_interval_in_order",
    "paired_interval",
    "paired_interval_in_order",
    "seeded_order",
    "t_interval",
]


def seeded_order(n: int, seed: int) -> NDArray[np.intp]:
    """The permutation the betting interval reads ``n`` values in: ``default_rng([seed, n])``."""
    if n < 0:
        raise ValueError("n must be non-negative")
    order: NDArray[np.intp] = np.random.default_rng([seed, n]).permutation(n)
    return order


def _check_alpha(alpha: float) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")


def _values(x: Sequence[float] | NDArray[np.float64], lo: float, hi: float) -> NDArray[np.float64]:
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        raise ValueError(f"need finite lo < hi, got lo={lo!r}, hi={hi!r}")
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"values must be one-dimensional, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)) or np.any(arr < lo) or np.any(arr > hi):
        raise ValueError(f"every value must be finite and within [{lo}, {hi}]")
    return arr


def _check_order(order: NDArray[np.intp] | Sequence[int], n: int) -> NDArray[np.intp]:
    perm = np.asarray(order, dtype=np.intp)
    if perm.shape != (n,) or not np.array_equal(np.sort(perm), np.arange(n)):
        raise ValueError(f"order must be a permutation of range({n})")
    return perm


def mean_interval_in_order(
    x: Sequence[float] | NDArray[np.float64],
    *,
    lo: float,
    hi: float,
    alpha: float,
    order: NDArray[np.intp] | Sequence[int],
) -> Interval:
    """Interval for the mean of ``x`` (values in ``[lo, hi]``); betting reads ``x[order]``.

    The t route (v0.2's guard) ignores ``order``.
    """
    _check_alpha(alpha)
    arr = _values(x, lo, hi)
    n = int(arr.size)
    if n == 0:
        return v2.mean_interval(arr, lo=lo, hi=hi, alpha=alpha)  # the whole range, no data
    if use_t(arr):
        return v2.mean_interval(arr, lo=lo, hi=hi, alpha=alpha)
    ordered = arr[_check_order(order, n)]
    width = hi - lo
    unit = np.clip((ordered - lo) / width, 0.0, 1.0)
    lower, upper = betting_interval(unit, alpha)
    return Interval(
        lo + lower * width, lo + upper * width, "betting", n, float(ordered.mean()), alpha
    )


def mean_interval(
    x: Sequence[float] | NDArray[np.float64], *, lo: float, hi: float, alpha: float, seed: int
) -> Interval:
    """Interval for the mean of ``x`` in ``[lo, hi]``; ``seed`` is the ``interval-order`` seed."""
    arr = _values(x, lo, hi)
    return mean_interval_in_order(
        arr, lo=lo, hi=hi, alpha=alpha, order=seeded_order(int(arr.size), seed)
    )


def paired_interval_in_order(
    a: Sequence[float] | NDArray[np.float64],
    b: Sequence[float] | NDArray[np.float64],
    *,
    lo: float,
    hi: float,
    alpha: float,
    order: NDArray[np.intp] | Sequence[int],
) -> Interval:
    """Interval for ``mean(a - b)``, paired by position; the betting route reads the pairs in
    ``order``. The t route (v0.2's guard) ignores ``order``."""
    _check_alpha(alpha)
    arr_a = _values(a, lo, hi)
    arr_b = _values(b, lo, hi)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"a and b differ in length: {arr_a.shape} and {arr_b.shape}")
    n = int(arr_a.size)
    if n == 0 or use_t(arr_a - arr_b):
        return v2.paired_interval(arr_a, arr_b, lo=lo, hi=hi, alpha=alpha)
    perm = _check_order(order, n)
    w = hi - lo
    diffs = arr_a[perm] - arr_b[perm]
    unit = np.clip((diffs + w) / (2.0 * w), 0.0, 1.0)
    lower, upper = betting_interval(unit, alpha)
    return Interval(
        -w + lower * 2.0 * w, -w + upper * 2.0 * w, "betting", n, float(diffs.mean()), alpha
    )


def paired_interval(
    a: Sequence[float] | NDArray[np.float64],
    b: Sequence[float] | NDArray[np.float64],
    *,
    lo: float,
    hi: float,
    alpha: float,
    seed: int,
) -> Interval:
    """Interval for ``mean(a - b)``; ``seed`` is the ``interval-order`` seed."""
    arr_a = _values(a, lo, hi)
    return paired_interval_in_order(
        arr_a,
        b,
        lo=lo,
        hi=hi,
        alpha=alpha,
        order=seeded_order(int(arr_a.size), seed),
    )


def t_interval(
    x: Sequence[float] | NDArray[np.float64], *, lo: float, hi: float, alpha: float
) -> Interval:
    """The Student-t interval for the mean of ``x``, clipped to ``[lo, hi]``, whatever ``n`` is.

    The arithmetic is v0.2's (``mean +/- t(1 - alpha/2, n - 1) s / sqrt(n)``). ``n`` below 2 has no
    spread to estimate: the interval is the whole range.
    """
    _check_alpha(alpha)
    arr = _values(x, lo, hi)
    n = int(arr.size)
    if n == 0:
        return Interval(lo, hi, "t", 0, None, alpha)
    if n == 1:
        return Interval(lo, hi, "t", 1, float(arr[0]), alpha)
    low, high, mean = v2._t_interval(arr, lo, hi, alpha)
    return Interval(low, high, "t", n, mean, alpha)
