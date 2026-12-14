"""``replay3``: equality with v0.2's ``replay``, a literal step loop, probes, input checks."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from _core_fixtures import (
    INF,
    Stub3,
    life,
    manifest_skip_reason,
    random_fleet,
    runs_identical,
    step_replay3,
    stubs_identical,
    traj,
)
from closed_loop_v2.conformal import (
    AdaptiveConformal,
    Quantiles,
    SplitConformal,
    fit_v1,
    make_v2l,
    make_v3l,
)
from closed_loop_v2.data import development_units
from closed_loop_v2.estimator import DEFAULT_PARAMS, Estimator, Prediction
from closed_loop_v2.policy import BoundRule
from closed_loop_v2.replay import orders, replay, replay_static
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from closed_loop_v3.methods import make_vo, make_vp, make_vr, probe_set
from closed_loop_v3.observation import V2Adapter
from closed_loop_v3.replay import replay3

SLOW_OK = settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
Q_CHOICES = [-1.2, -0.3, 0.0, 0.8, 1.7, -INF, INF]


def v2_method(kind: str, rng: np.random.Generator, *, pool_size: int, gamma: float, window: int):
    """A fresh v0.2 method; calling it twice with the same ``rng`` state gives two equal ones."""
    if kind == "v1":
        lo, hi = rng.choice(Q_CHOICES, size=2)
        return SplitConformal(Quantiles(float(lo), float(hi)))
    pool = rng.normal(0.0, 1.0, size=pool_size)
    seed = int(rng.integers(0, 1000))
    return AdaptiveConformal(
        pool,
        alpha=0.1,
        gamma=gamma,
        window=window,
        rule="naive" if kind == "v2l" else "skip",
        seed=seed,
    )


# ----------------------------------------------------------------------------- equality with v0.2


@pytest.mark.parametrize("kind", ["v1", "v2l", "v3l"])
@pytest.mark.parametrize("closed", [False, True])
@SLOW_OK
@given(
    seed=st.integers(0, 10**6),
    n_lives=st.integers(1, 16),
    k=st.integers(1, 6),
    cap=st.sampled_from([None, 4, 12]),
    h=st.sampled_from([None, -INF, INF, 0.0, 2.5, 6.0]),
    pool_size=st.integers(1, 30),
    gamma=st.sampled_from([0.0, 0.02, 0.3, 3.0]),
    window=st.sampled_from([2, 50]),
)
def test_replay3_with_probes_off_equals_v2_replay_bit_for_bit(
    kind: str,
    closed: bool,
    seed: int,
    n_lives: int,
    k: int,
    cap: int | None,
    h: float | None,
    pool_size: int,
    gamma: float,
    window: int,
) -> None:
    """V1, V2L and V3L, open and closed loop, tiny pools (infinite quantiles) and ``gamma`` 3.0
    (``alpha_t`` leaves ``(0, 2)`` after one life), ``h`` of ``-inf`` and ``inf``."""
    rng = np.random.default_rng(seed)
    lives = random_fleet(rng, n_lives, cap=cap)
    order = rng.permutation(n_lives)
    rule = BoundRule(h if h is not None else 3.0) if closed else None
    state = rng.bit_generator.state
    want_m = v2_method(kind, rng, pool_size=pool_size, gamma=gamma, window=window)
    rng.bit_generator.state = state
    got_m = v2_method(kind, rng, pool_size=pool_size, gamma=gamma, window=window)
    want = replay(lives, want_m, rule, k=k, order=order)
    got = replay3(lives, V2Adapter(got_m), rule, k=k, order=order, probes=())
    assert runs_identical(got, want)
    if isinstance(want_m, AdaptiveConformal):
        assert isinstance(got_m, AdaptiveConformal)
        assert got_m.alpha_t == want_m.alpha_t
        assert got_m.pool == want_m.pool


def test_the_equivalence_cases_reach_infinite_quantiles_and_replacements() -> None:
    """A guard on the test above: the extreme settings it draws really give infinite quantiles."""
    rng = np.random.default_rng(0)
    lives = random_fleet(rng, 12)
    tiny = AdaptiveConformal([0.0], alpha=0.1, gamma=0.02, window=2, rule="naive", seed=1)
    assert tiny.quantiles().q_lo == -INF and tiny.quantiles().q_hi == INF  # a pool of one score
    run = replay3(lives, V2Adapter(tiny), BoundRule(3.0), k=3, order=np.arange(12))
    assert all(lr.end == "replaced" and lr.tau == 0 for lr in run.lives)  # -inf fires at row 0
    wild = AdaptiveConformal(
        rng.normal(size=5), alpha=0.1, gamma=3.0, window=50, rule="naive", seed=1
    )

    class Spy(V2Adapter):
        seen: list[Quantiles] = []

        def quantiles(self) -> Quantiles:
            q = super().quantiles()
            self.seen.append(q)
            return q

    run = replay3(lives, Spy(wild), BoundRule(3.0), k=3, order=np.arange(12))
    assert any(not np.isfinite(q.q_lo) or not np.isfinite(q.q_hi) for q in Spy.seen)
    assert any(np.isfinite(q.q_lo) and np.isfinite(q.q_hi) for q in Spy.seen)  # and finite ones
    assert run.quantile_changes >= 3 and any(lr.end == "replaced" for lr in run.lives)


# ----------------------------------------------------------------------------- the literal loop


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize("cap", [None, 8])
def test_replay3_equals_the_step_by_step_schedule(seed: int, closed: bool, cap: int | None) -> None:
    rng = np.random.default_rng(seed)
    lives = random_fleet(rng, int(rng.integers(1, 14)), cap=cap)
    n = len(lives)
    k = int(rng.integers(1, 6))
    order = rng.permutation(n)
    probes = [int(u) for u in np.flatnonzero(rng.random(n) < 0.3)]
    rule = BoundRule(float(rng.uniform(-2.0, 6.0))) if closed else None
    fast, slow = Stub3(step=0.3), Stub3(step=0.3)
    got = replay3(lives, fast, rule, k=k, order=order, probes=probes)
    want = step_replay3(lives, slow, rule, k=k, order=order, probes=probes)
    assert runs_identical(got, want)
    assert stubs_identical(fast, slow)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("arm", ["vo", "vr", "vp"])
def test_the_adaptive_arms_follow_the_literal_schedule(seed: int, arm: str) -> None:
    rng = np.random.default_rng(300 + seed)
    calib = random_fleet(rng, 14)
    lives = random_fleet(rng, 20, max_len=30)
    n = len(lives)
    factory = {"vo": make_vo, "vr": make_vr, "vp": make_vp}[arm]
    a = factory(calib, seed=seed, alpha=0.1, gamma=0.2, window=40)
    b = factory(calib, seed=seed, alpha=0.1, gamma=0.2, window=40)
    order = rng.permutation(n)
    probes = [int(u) for u in np.flatnonzero(rng.random(n) < 0.25)]
    rule = BoundRule(2.0)
    got = replay3(lives, a, rule, k=4, order=order, probes=probes)
    want = step_replay3(lives, b, rule, k=4, order=order, probes=probes)
    assert runs_identical(got, want)
    assert a.alpha_t == b.alpha_t and a.pool == b.pool
    assert a.alpha_t != 0.1 or arm == "vp"  # the arm moved (VP may see no probe in a small fleet)


def test_hand_made_schedule_with_a_probe() -> None:
    # lives of 3, 2 and 2 rows; two slots; the rule fires on every row (h = inf) except for life 0,
    # a probe. Step 0: slot 0 life 0 row 0 (probe: runs on), slot 1 life 1 row 0 (replaced at once).
    lives = [life([5, 4, 3]), life([7, 6]), life([9, 8])]
    stub = Stub3(q_lo=0.0, q_hi=1.0, step=0.0)
    run = replay3(lives, stub, BoundRule(INF), k=2, order=[0, 1, 2], probes={0})
    # step 0: life 1 resolves (replaced, tau 0); slot 1 takes life 2 at step 1
    # step 1: slot 0 life 0 row 1; slot 1 life 2 row 0: replaced (tau 0)
    # step 2: slot 0 life 0 row 2 (last row): a failure
    assert run.resolved == (1, 2, 0)
    assert run.n_steps == 3
    l0, l1, l2 = run.lives
    assert (l0.end, l0.tau, l0.slot, l0.start_step, l0.end_step) == ("failed", 2, 0, 0, 2)
    assert (l1.end, l1.tau, l1.slot, l1.start_step, l1.end_step) == ("replaced", 0, 1, 0, 0)
    assert (l2.end, l2.tau, l2.slot, l2.start_step, l2.end_step) == ("replaced", 0, 1, 1, 1)
    assert [o.probe for o, _ in stub.calls] == [False, False, True]


# ----------------------------------------------------------------------------- probes


def test_a_probe_always_fails_at_its_last_row_with_exact_labels() -> None:
    rng = np.random.default_rng(11)
    lives = random_fleet(rng, 18)
    probes = {1, 4, 7, 9, 16}
    stub = Stub3(q_lo=-INF, q_hi=INF, step=0.0)  # lo = -inf: the rule fires on row 0 for everyone
    run = replay3(lives, stub, BoundRule(0.0), k=3, order=rng.permutation(18), probes=probes)
    for u, lr in enumerate(run.lives):
        n = lives[u][0].n
        if u in probes:
            assert lr.end == "failed" and lr.tau == n - 1 and lr.lo.shape == (n,)
        else:
            assert lr.end == "replaced" and lr.tau == 0
    for obs, _ in stub.calls:
        assert obs.probe == (obs.life in probes)
        if obs.probe:
            assert obs.end == "failed" and obs.labels.observed_failure
            assert obs.labels.scores is not None and obs.labels.scores.shape == (obs.tau + 1,)
            assert set(np.unique(obs.labels.status)) <= {0, 1}  # HIT or MISS only
            np.testing.assert_array_equal(obs.labels.status, obs.truth_status)
        else:
            assert not obs.labels.observed_failure


@pytest.mark.parametrize("seed", range(8))
def test_with_a_static_method_probes_change_only_the_probe_lives(seed: int) -> None:
    """Quantiles that never move make every life independent: a non-probe life is exactly what
    v0.2 gives it, a probe is exactly its open-loop life, whatever the slot timing."""
    rng = np.random.default_rng(40 + seed)
    lives = random_fleet(rng, 12)
    q = Quantiles(-1.0, 1.5)
    rule = BoundRule(3.0)
    closed = replay_static(lives, q, rule)
    opened = replay_static(lives, q, None)
    probes = {int(u) for u in np.flatnonzero(rng.random(12) < 0.4)}
    k = int(rng.integers(1, 6))
    run = replay3(
        lives, V2Adapter(SplitConformal(q)), rule, k=k, order=rng.permutation(12), probes=probes
    )
    for u, lr in enumerate(run.lives):
        ref = opened.lives[u] if u in probes else closed.lives[u]
        assert lr.same_outcome(ref), u
    unprobed = replay3(lives, V2Adapter(SplitConformal(q)), rule, k=k, order=np.arange(12))
    assert unprobed.same_lives(closed)


def test_probes_in_the_open_loop_change_nothing_but_the_flag() -> None:
    rng = np.random.default_rng(2)
    lives = random_fleet(rng, 9)
    order = rng.permutation(9)
    a, b = Stub3(step=0.2), Stub3(step=0.2)
    r0 = replay3(lives, a, None, k=3, order=order)
    r1 = replay3(lives, b, None, k=3, order=order, probes=[0, 3, 8])
    assert runs_identical(r0, r1)
    assert [o.probe for o, _ in b.calls] == [o.life in (0, 3, 8) for o, _ in b.calls]
    assert not any(o.probe for o, _ in a.calls)


def test_every_life_a_probe_is_the_open_loop() -> None:
    rng = np.random.default_rng(8)
    lives = random_fleet(rng, 10)
    order = rng.permutation(10)
    open_run = replay3(lives, Stub3(step=0.2), None, k=4, order=order)
    all_probes = replay3(lives, Stub3(step=0.2), BoundRule(5.0), k=4, order=order, probes=range(10))
    assert runs_identical(open_run, all_probes)


def test_probes_may_be_any_collection_of_whole_numbers() -> None:
    lives = [life([5.0, 4.0]), life([3.0, 2.0]), life([1.0, 0.0])]
    ref = replay3(lives, Stub3(), BoundRule(INF), k=1, order=[0, 1, 2], probes=[1])
    for probes in ({1}, frozenset({1}), (1, 1), np.array([1]), [np.int64(1)], iter([1])):
        got = replay3(lives, Stub3(), BoundRule(INF), k=1, order=[0, 1, 2], probes=probes)  # type: ignore[arg-type]
        assert runs_identical(got, ref)
    assert ref.lives[1].end == "failed" and ref.lives[0].end == "replaced"


def test_probe_set_feeds_replay3() -> None:
    lives = random_fleet(np.random.default_rng(4), 30)
    probes = probe_set(9, 2, 30, 0.3)
    assert 0 < len(probes) < 30
    run = replay3(
        lives,
        Stub3(q_lo=-INF, q_hi=INF, step=0.0),
        BoundRule(0.0),
        k=5,
        order=np.arange(30),
        probes=probes,
    )
    assert {u for u, lr in enumerate(run.lives) if lr.end == "failed"} == probes


# ----------------------------------------------------------------------------- inputs


def test_input_checks() -> None:
    lives = [life([1.0, 2.0]), life([3.0])]
    ok = {"k": 1, "order": [0, 1]}
    with pytest.raises(ValueError, match="at least 1"):
        replay3(lives, Stub3(), None, k=0, order=[0, 1])
    with pytest.raises(ValueError, match="at least 1"):
        replay3(lives, Stub3(), None, k=-3, order=[0, 1])
    for bad_order in ([0, 0], [0], [0, 1, 2], [1, 2], [-1, 0]):
        with pytest.raises(ValueError, match="permutation"):
            replay3(lives, Stub3(), None, k=1, order=bad_order)
    for bad_probe in ([2], [-1], [0, 5]):
        with pytest.raises(ValueError, match="outside"):
            replay3(lives, Stub3(), None, probes=bad_probe, **ok)
    for bad_probe in ([0.5], [True], [1.5]):
        with pytest.raises(ValueError, match="whole numbers"):
            replay3(lives, Stub3(), None, probes=bad_probe, **ok)  # type: ignore[arg-type]
    mismatch = [(traj(3), Prediction(np.zeros(2), np.ones(2)))]
    with pytest.raises(ValueError, match="predictions"):
        replay3(mismatch, Stub3(), None, k=1, order=[0])


def test_an_empty_fleet_is_an_empty_run() -> None:
    run = replay3([], Stub3(), BoundRule(1.0), k=3, order=[])
    assert run.lives == () and run.n_steps == 0 and run.resolved == ()


def test_quantiles_are_read_once_at_the_start_and_once_per_resolution_step() -> None:
    """v0.2's jump algorithm: no read per global step (the lives end at steps 2 and 3)."""
    calls = {"n": 0}

    class Counting:
        def quantiles(self) -> Quantiles:
            calls["n"] += 1
            return Quantiles(0.0, 1.0)

        def observe(self, obs) -> None:
            return None

    lives = [life([3.0, 2.0, 1.0]), life([4.0, 3.0, 2.0, 1.0])]
    run = replay3(lives, Counting(), None, k=2, order=[0, 1])
    assert run.n_steps == 4
    assert calls["n"] == 3  # the initial read and one for each of the two resolution steps


# ----------------------------------------------------------------------------- real dev units


@pytest.fixture(scope="module")
def real_fleet():
    """Predictions on a few FD001 dev units from a deliberately small fit; calib units for pools.

    Only dev and calib units are read, through ``development_units``.
    """
    with pytest.MonkeyPatch.context() as mp:
        reason = manifest_skip_reason(mp)
        if reason is not None:
            pytest.skip(reason)
        small = dataclasses.replace(DEFAULT_PARAMS, max_iter=30)
        dev = [t.capped(125) for t in development_units("dev", ["FD001"])]
        calib = [t.capped(125) for t in development_units("calib", ["FD001"])]
    est = Estimator.fit(dev[:15], small, seed=7)
    fleet = [(t, est.predict(t)) for t in dev[15:25]]
    calib_pairs = [(t, est.predict(t)) for t in calib]
    return fleet, calib_pairs


@pytest.mark.data
@pytest.mark.parametrize("kind", ["v1", "v2l", "v3l"])
@pytest.mark.parametrize("h", [None, 5.0, 40.0])
def test_equality_with_v2_replay_on_real_dev_predictions(real_fleet, kind: str, h) -> None:
    fleet, calib = real_fleet
    order = orders(len(fleet), 1, seed=5)[0]
    rule = None if h is None else BoundRule(h)

    def fresh():
        if kind == "v1":
            return fit_v1(calib, seed=3)
        return (make_v2l if kind == "v2l" else make_v3l)(calib, seed=3, gamma=0.1)

    want_m, got_m = fresh(), fresh()
    want = replay(fleet, want_m, rule, k=4, order=order)
    got = replay3(fleet, V2Adapter(got_m), rule, k=4, order=order)
    assert runs_identical(got, want)
    if kind != "v1":
        assert got_m.alpha_t == want_m.alpha_t and got_m.pool == want_m.pool  # type: ignore[union-attr]
    if h == 40.0:
        assert any(lr.end == "replaced" for lr in got.lives)


@pytest.mark.data
def test_the_new_arms_follow_the_literal_loop_on_real_dev_predictions(real_fleet) -> None:
    fleet, calib = real_fleet
    order = orders(len(fleet), 1, seed=6)[0]
    probes = probe_set(1, 0, len(fleet), 0.3)
    for factory in (make_vo, make_vr, make_vp):
        a, b = factory(calib, seed=2, gamma=0.1), factory(calib, seed=2, gamma=0.1)
        got = replay3(fleet, a, BoundRule(30.0), k=3, order=order, probes=probes)
        want = step_replay3(fleet, b, BoundRule(30.0), k=3, order=order, probes=probes)
        assert runs_identical(got, want)
        assert a.alpha_t == b.alpha_t and a.pool == b.pool
