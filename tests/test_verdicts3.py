"""Verdict rules (ADR 0001, section 5): they partition the plane of intervals, edges included."""

from __future__ import annotations

import math
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from closed_loop_v3.stats import Interval
from closed_loop_v3.verdicts import (
    ANCHOR_MISMATCH_NOTE,
    ANCHOR_TOL,
    BAND,
    CAUSE_MARGIN,
    N_PRIMARY,
    PRIMARY_ALPHA,
    PRIMARY_CLAIMS,
    SECONDARY_ALPHA,
    apply_anchor_rule,
    cause_verdict,
    holds_verdict,
    verdict_of_claim,
)

FAST = settings(max_examples=200, deadline=None)
ends = st.floats(min_value=-1.0, max_value=1.0, allow_nan=False)


def iv(low: float, high: float) -> Interval:
    return Interval(low, high, "t", 100, (low + high) / 2.0, PRIMARY_ALPHA)


def test_the_registered_constants() -> None:
    assert BAND == 0.03 and CAUSE_MARGIN == 0.03
    assert N_PRIMARY == 5 and PRIMARY_ALPHA == 0.05 / 5 and SECONDARY_ALPHA == 0.05
    assert ANCHOR_TOL == 1e-9
    assert PRIMARY_CLAIMS == ("C3-ORACLE", "C3-CAUSE", "C3-RTR")


# ----------------------------------------------------------------------------- C3-ORACLE, C3-RTR


@pytest.mark.parametrize(
    ("low", "high", "label"),
    [
        (-0.02, 0.02, "win"),
        (-0.03, 0.03, "win"),  # the ends of the band are inside it
        (0.0, 0.0, "win"),
        (-0.04, 0.02, "inconclusive"),  # crosses the lower edge
        (0.0, 0.0300001, "inconclusive"),  # crosses the upper edge by a hair
        (-0.5, 0.5, "inconclusive"),
        (0.0300001, 0.1, "loss"),  # wholly above +band
        (-0.1, -0.0300001, "loss"),  # wholly below -band
        (0.03, 0.05, "inconclusive"),  # low == band is not above it
        (-0.05, -0.03, "inconclusive"),  # high == -band is not below it
    ],
)
def test_holds_verdict_cases(low: float, high: float, label: str) -> None:
    assert holds_verdict(iv(low, high)) == label


@FAST
@given(a=ends, b=ends)
def test_holds_verdict_partitions_the_plane(a: float, b: float) -> None:
    low, high = min(a, b), max(a, b)
    label = holds_verdict(iv(low, high))
    inside = -BAND <= low and high <= BAND
    outside = low > BAND or high < -BAND
    assert not (inside and outside)  # the two tests never both hold
    assert label == ("win" if inside else "loss" if outside else "inconclusive")
    # a monotone reading: widening an interval never turns an undecided one into a decided one
    wider = holds_verdict(iv(low - 0.01, high + 0.01))
    if label == "inconclusive":
        assert wider == "inconclusive"


@FAST
@given(low=ends, high=ends)
def test_an_empty_interval_is_inconclusive_in_every_rule(low: float, high: float) -> None:
    if low <= high:
        return
    assert holds_verdict(iv(low, high)) == "inconclusive"
    assert cause_verdict(iv(low, high)) == "inconclusive"


def test_an_empty_interval_is_inconclusive_even_where_it_would_read_as_a_win_or_loss() -> None:
    assert holds_verdict(iv(0.02, -0.02)) == "inconclusive"  # would be inside the band
    assert holds_verdict(iv(0.9, 0.5)) == "inconclusive"  # would be above it
    assert cause_verdict(iv(0.9, 0.5)) == "inconclusive"  # would be above the margin


# ----------------------------------------------------------------------------- C3-CAUSE


@pytest.mark.parametrize(
    ("low", "high", "label"),
    [
        (0.03, 0.08, "win"),  # the margin is reached: low >= margin
        (0.05, 0.1, "win"),
        (0.0299999, 0.08, "inconclusive"),
        (-0.01, 0.1, "inconclusive"),
        (-0.01, 0.0299999, "loss"),  # the upper end is below the margin
        (-0.5, 0.0, "loss"),
        (0.0, 0.03, "inconclusive"),  # high == margin is not below it
        (0.03, 0.03, "win"),
    ],
)
def test_cause_verdict_cases(low: float, high: float, label: str) -> None:
    assert cause_verdict(iv(low, high)) == label


@FAST
@given(a=ends, b=ends)
def test_cause_verdict_partitions_the_plane(a: float, b: float) -> None:
    low, high = min(a, b), max(a, b)
    label = cause_verdict(iv(low, high))
    win, loss = low >= CAUSE_MARGIN, high < CAUSE_MARGIN
    assert not (win and loss)
    assert label == ("win" if win else "loss" if loss else "inconclusive")


def test_the_rules_take_their_band_and_margin_as_arguments() -> None:
    assert holds_verdict(iv(-0.04, 0.04), band=0.05) == "win"
    assert cause_verdict(iv(0.04, 0.09), margin=0.05) == "inconclusive"


# ----------------------------------------------------------------------------- the anchor rule


@pytest.mark.parametrize("label", ["win", "loss", "inconclusive"])
def test_a_mismatch_makes_any_label_inconclusive(label: str) -> None:
    assert apply_anchor_rule(label, True) == "inconclusive"  # type: ignore[arg-type]
    assert apply_anchor_rule(label, False) == label  # type: ignore[arg-type]
    assert "inconclusive by rule" in ANCHOR_MISMATCH_NOTE


def _claim(name: str, low: float, high: float, mismatch: bool = False) -> dict[str, Any]:
    key = "diff" if name == "C3-CAUSE" else "gap"
    return {
        "claim": name,
        "primary": True,
        "anchor_mismatch": mismatch,
        "intervals": {key: iv(low, high).to_dict()},
    }


def test_verdict_of_claim_rebuilds_the_label_from_the_stored_interval() -> None:
    assert verdict_of_claim(_claim("C3-ORACLE", -0.01, 0.01)) == "win"
    assert verdict_of_claim(_claim("C3-RTR", 0.04, 0.09)) == "loss"
    assert verdict_of_claim(_claim("C3-CAUSE", 0.04, 0.09)) == "win"
    assert verdict_of_claim(_claim("C3-CAUSE", -0.04, 0.01)) == "loss"
    # the anchor rule overrides all three
    for name, (low, high) in (
        ("C3-ORACLE", (-0.01, 0.01)),
        ("C3-RTR", (0.04, 0.09)),
        ("C3-CAUSE", (0.04, 0.09)),
    ):
        assert verdict_of_claim(_claim(name, low, high, mismatch=True)) == "inconclusive"


def test_a_secondary_row_has_no_label_and_an_unknown_primary_raises() -> None:
    assert verdict_of_claim({"claim": "C3-VP", "primary": False, "intervals": {}}) is None
    assert verdict_of_claim({"claim": "C3-ORACLE", "primary": False}) is None
    with pytest.raises(ValueError, match="unknown primary claim"):
        verdict_of_claim({"claim": "C3-NEW", "primary": True, "intervals": {}})
    with pytest.raises(KeyError):
        verdict_of_claim({"claim": "C3-ORACLE", "primary": True, "intervals": {}})


def test_a_stored_infinite_end_is_read_as_infinite() -> None:
    claim = _claim("C3-ORACLE", 0.0, 0.0)
    claim["intervals"]["gap"]["high"] = "inf"
    assert math.isinf(Interval.from_dict(claim["intervals"]["gap"]).high)
    assert verdict_of_claim(claim) == "inconclusive"
