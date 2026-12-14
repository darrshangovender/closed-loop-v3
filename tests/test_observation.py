"""``LifeObservation``, ``truth_status`` and ``V2Adapter`` (ADR 0001, section 3)."""

from __future__ import annotations

import numpy as np
import pytest
from _core_fixtures import INF, Stub3, life, random_fleet, step_replay3, stubs_identical
from closed_loop_v2.conformal import (
    AdaptiveConformal,
    LifeLabels,
    Quantiles,
    SplitConformal,
    Status,
    life_labels,
)
from closed_loop_v2.estimator import Prediction
from closed_loop_v2.policy import BoundRule
from hypothesis import given, settings
from hypothesis import strategies as st

from closed_loop_v3.observation import LifeObservation, V2Adapter, truth_status_of
from closed_loop_v3.replay import replay3


class CountingV2:
    """A v0.2 method that records the labels it is given."""

    def __init__(self) -> None:
        self.q = Quantiles(0.0, 1.0)
        self.seen: list[LifeLabels] = []

    def quantiles(self) -> Quantiles:
        return self.q

    def observe_life(self, labels: LifeLabels) -> None:
        self.seen.append(labels)


def test_truth_status_of_by_hand() -> None:
    rul = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    lo = np.array([5.0, 4.5, 0.0, 3.0])
    hi = np.array([5.0, 6.0, 2.5, 3.5])
    got = truth_status_of(rul, lo, hi)  # only rows 0..3 are read
    # row 0: 5 in [5, 5] HIT (both ends inclusive); row 1: 4 below 4.5 MISS;
    # row 2: 3 above 2.5 MISS; row 3: 2 below 3 MISS
    assert list(got) == [Status.HIT, Status.MISS, Status.MISS, Status.MISS]
    assert got.dtype == np.int8
    # the inclusive ends on each side, and infinite bounds
    assert list(truth_status_of([2.0, 2.0], np.array([2.0, -INF]), np.array([2.0, INF]))) == [
        Status.HIT,
        Status.HIT,
    ]
    assert list(truth_status_of([2.0, 2.0], np.array([INF, -INF]), np.array([INF, -INF]))) == [
        Status.MISS,
        Status.MISS,
    ]


def test_truth_status_of_input_checks() -> None:
    with pytest.raises(ValueError, match="equal length"):
        truth_status_of(np.zeros(3), np.zeros(3), np.zeros(2))
    with pytest.raises(ValueError, match="equal length"):
        truth_status_of(np.zeros(2), np.zeros(3), np.zeros(3))
    assert truth_status_of(np.zeros(2), np.zeros(0), np.zeros(0)).shape == (0,)


@settings(max_examples=60, deadline=None)
@given(
    seed=st.integers(0, 10**6),
    closed=st.booleans(),
    cap=st.sampled_from([None, 3, 8, 30]),
    k=st.integers(1, 5),
)
def test_truth_status_is_consistent_with_every_known_label(
    seed: int, closed: bool, cap: int | None, k: int
) -> None:
    rng = np.random.default_rng(seed)
    lives = random_fleet(rng, int(rng.integers(1, 14)), cap=cap)
    stub = Stub3(step=0.3)
    rule = BoundRule(float(rng.uniform(-2.0, 6.0))) if closed else None
    replay3(lives, stub, rule, k=k, order=rng.permutation(len(lives)))
    for obs, _ in stub.calls:
        t, _p = lives[obs.life]
        rul = t.rul()[: obs.tau + 1]
        ts, lab = obs.truth_status, obs.labels.status
        assert ts.shape == (obs.tau + 1,) and set(np.unique(ts)) <= {Status.HIT, Status.MISS}
        # the definition, written out
        np.testing.assert_array_equal(ts == Status.HIT, (obs.lo <= rul) & (rul <= obs.hi))
        if obs.end == "failed":
            np.testing.assert_array_equal(ts, lab)  # an observed failure: the labels are exact
        miss = ts == Status.MISS
        assert not np.any(miss & (lab == Status.HIT))  # a known HIT is a truth HIT
        assert np.all(miss[lab == Status.MISS])  # a known MISS is a truth MISS
        lower_hit = lab == Status.LOWER_HIT  # truth >= b >= lo: never a lower-side miss
        assert not np.any(lower_hit & (rul < obs.lo))
        # UNKNOWN rows can go either way; across the whole run both outcomes must be possible,
        # which the hand case below pins down


def test_truth_status_of_an_unknown_row_can_be_either() -> None:
    # true remaining life 4, 3, 2, 1, 0; replaced at row 2 (lo -0.3 <= h 1)
    lives = [life([4.5, 6.0, 0.2, 9.0, 9.0], s=0.5)]
    stub = Stub3(q_lo=-1.0, q_hi=1.0, step=0.0)  # bounds [m - 0.5, m + 0.5]
    run = replay3(lives, stub, BoundRule(1.0), k=1, order=[0])
    assert run.lives[0].tau == 2
    obs, _ = stub.calls[0]
    # bounds [4, 5], [5.5, 6.5], [-0.3, 0.7]; b = 2, 1, 0; truth 4, 3, 2
    assert list(obs.labels.status) == [Status.UNKNOWN, Status.UNKNOWN, Status.LOWER_HIT]
    # the two UNKNOWN rows go opposite ways (4 is inside [4, 5], 3 is below 5.5), and the
    # LOWER_HIT row is a miss because the truth 2 is above 0.7
    assert list(obs.truth_status) == [Status.HIT, Status.MISS, Status.MISS]


def test_truth_status_on_a_capped_life_uses_the_capped_truth() -> None:
    # cap 2: truth is min(RUL, 2) = 2, 2, 2, 1, 0 ; replaced at row 3
    t, p = life([9.0, 9.0, 9.0, 1.0, 9.0], s=1.0)
    lives = [(t.capped(2), p)]
    stub = Stub3(q_lo=-7.5, q_hi=-6.0, step=0.0)  # bounds m - 7.5 .. m - 6, limited to 2
    replay3(lives, stub, BoundRule(-6.0), k=1, order=[0])
    obs, _ = stub.calls[0]
    assert obs.cap == 2.0 and obs.tau == 3
    # rows 0..2 bounds [1.5, 2] (hi 3 limited to 2): truth 2 inside: HIT; row 3: [-6.5, -5]: 1 above
    assert list(obs.truth_status) == [Status.HIT, Status.HIT, Status.HIT, Status.MISS]
    assert list(obs.labels.status) == [Status.HIT, Status.HIT, Status.UNKNOWN, Status.MISS]


def test_the_arrays_of_an_observation_are_read_only_copies() -> None:
    lives = [life([5.0, 4.0, 3.0])]
    stub = Stub3()
    run = replay3(lives, stub, None, k=1, order=[0])
    obs, _ = stub.calls[0]
    for arr in (obs.m, obs.s, obs.lo, obs.hi):
        assert not arr.flags.writeable
    assert obs.m is not lives[0][1].m and not np.shares_memory(obs.m, lives[0][1].m)
    assert not np.shares_memory(obs.lo, run.lives[0].lo)
    run.lives[0].lo[0] = 123.0  # the run's own arrays stay writable and separate
    assert obs.lo[0] != 123.0


def test_v2_adapter_forwards_the_labels_and_the_quantiles() -> None:
    inner = CountingV2()
    adapter = V2Adapter(inner)
    assert adapter.method is inner and adapter.quantiles() == Quantiles(0.0, 1.0)
    lives = [life([5.0, 4.0, 3.0]), life([2.0, 1.0])]
    stub = Stub3()
    replay3(lives, stub, BoundRule(3.5), k=1, order=[0, 1])
    for obs, _ in stub.calls:
        adapter.observe(obs)
    assert [a is o.labels for a, (o, _) in zip(inner.seen, stub.calls, strict=True)] == [True] * 2


def test_v2_adapter_runs_a_real_v2_method_end_to_end() -> None:
    aci = AdaptiveConformal([-1.0, 0.0, 1.0], alpha=0.1, gamma=0.5, rule="naive", seed=3)
    split = SplitConformal(Quantiles(-1.0, 1.0))
    rng = np.random.default_rng(5)
    lives = random_fleet(rng, 6)
    for method in (aci, split):
        run = replay3(lives, V2Adapter(method), BoundRule(2.0), k=2, order=np.arange(6))
        assert len(run.resolved) == 6
    assert aci.alpha_t != 0.1  # the adaptive one was updated


def test_the_observation_fields_describe_the_life() -> None:
    t, p = life([6.0, 4.0, 1.0, 9.0, 9.0], s=1.0)
    lives = [(t, p), life([3.0, 2.0], unit=2)]
    stub = Stub3(q_lo=0.0, q_hi=1.0, step=0.0)
    replay3(lives, stub, BoundRule(1.0), k=1, order=[0, 1], probes=[1])
    first, second = (o for o, _ in stub.calls)
    assert (first.life, first.end, first.tau, first.probe, first.cap) == (
        0,
        "replaced",
        2,
        False,
        INF,
    )
    np.testing.assert_array_equal(first.m, [6.0, 4.0, 1.0])
    np.testing.assert_array_equal(first.s, [1.0, 1.0, 1.0])
    np.testing.assert_array_equal(first.lo, [6.0, 4.0, 1.0])
    np.testing.assert_array_equal(first.hi, [7.0, 5.0, 2.0])
    assert (second.life, second.end, second.tau, second.probe) == (1, "failed", 1, True)
    assert second.labels.observed_failure and second.labels.scores is not None


def test_observation_matches_a_literal_construction() -> None:
    rng = np.random.default_rng(3)
    lives = random_fleet(rng, 9)
    a, b = Stub3(step=0.2), Stub3(step=0.2)
    replay3(lives, a, BoundRule(3.0), k=3, order=np.arange(9))
    step_replay3(lives, b, BoundRule(3.0), k=3, order=np.arange(9))
    assert stubs_identical(a, b)


def test_observation_is_a_frozen_dataclass() -> None:
    labels = life_labels(np.zeros(1), Prediction(np.zeros(1), np.ones(1)), np.zeros(1), np.zeros(1))
    obs = LifeObservation(
        0, "failed", 0, False, labels, np.zeros(1, dtype=np.int8),
        np.zeros(1), np.ones(1), np.zeros(1), np.zeros(1), INF,
    )  # fmt: skip
    with pytest.raises(AttributeError):
        obs.tau = 3  # type: ignore[misc]
