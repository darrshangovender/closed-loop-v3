"""Block sensitivity: ten disjoint fleets, each with its own learner (ADR 0001, section 5)."""

from __future__ import annotations

import numpy as np
import pytest
from _core_fixtures import random_fleet
from closed_loop_v2.policy import BoundRule
from hypothesis import given, settings
from hypothesis import strategies as st

from closed_loop_v3.blocks import BLOCK_ARMS, N_BLOCKS, block_orders, partition, run_blocks

FAST = settings(max_examples=40, deadline=None)


# ----------------------------------------------------------------------------- the partition


@FAST
@given(
    n_blocks=st.integers(min_value=1, max_value=12),
    extra=st.integers(min_value=0, max_value=200),
    seed=st.integers(min_value=0, max_value=2**32),
)
def test_blocks_are_disjoint_cover_everything_and_differ_by_at_most_one(
    n_blocks: int, extra: int, seed: int
) -> None:
    n = n_blocks + extra
    parts = partition(n, n_blocks, seed)
    assert len(parts) == n_blocks
    flat = np.concatenate(parts)
    assert sorted(flat.tolist()) == list(range(n))  # disjoint and complete
    sizes = [p.size for p in parts]
    assert max(sizes) - min(sizes) <= 1 and min(sizes) >= 1
    for p in parts:
        assert np.all(np.diff(p) > 0)  # unit-key order inside a block


def test_the_partition_is_seeded() -> None:
    a = partition(373, N_BLOCKS, 17)
    assert [p.tolist() for p in a] == [p.tolist() for p in partition(373, N_BLOCKS, 17)]
    assert [p.tolist() for p in a] != [p.tolist() for p in partition(373, N_BLOCKS, 18)]
    assert sorted(p.size for p in a) == [37, 37, 37, 37, 37, 37, 37, 38, 38, 38]
    perm = np.random.default_rng(17).permutation(373)
    assert np.array_equal(np.sort(perm[:38]), a[0])  # numpy's array_split of the seeded permutation


def test_too_few_units_or_blocks_are_refused() -> None:
    with pytest.raises(ValueError, match="cannot fill"):
        partition(5, 10, 1)
    with pytest.raises(ValueError, match="at least 1"):
        partition(5, 0, 1)
    assert N_BLOCKS == 10 and BLOCK_ARMS == ("V2L", "VO", "VR")


# ----------------------------------------------------------------------------- the orders


def test_block_orders_are_permutations_keyed_by_seed_block_and_row() -> None:
    orders = block_orders(12, 4, 99, 3)
    assert orders.shape == (4, 12)
    for j in range(4):
        assert sorted(orders[j].tolist()) == list(range(12))
        assert np.array_equal(orders[j], np.random.default_rng([99, 3, j]).permutation(12))
    assert not np.array_equal(orders, block_orders(12, 4, 99, 4))  # another block
    assert not np.array_equal(orders, block_orders(12, 4, 98, 3))  # another seed
    assert not np.array_equal(orders[0], orders[1])
    assert block_orders(12, 0, 99, 3).shape == (0, 12)
    with pytest.raises(ValueError):
        block_orders(12, -1, 99, 3)


# ----------------------------------------------------------------------------- the run


def _fleet(n: int, seed: int = 1):
    return random_fleet(np.random.default_rng(seed), n, max_len=18)


def _run(n: int = 24, n_blocks: int = 4, seed: int = 1, **overrides):
    lives = _fleet(n, seed)
    keys = [f"FD001/{i + 1}" for i in range(n)]
    calib = _fleet(30, seed + 100)
    kw = dict(
        k=3,
        r=2,
        alpha=0.1,
        gamma=0.02,
        window=50,
        stratum_m=5.0,
        calib_seed=7,
        orders_seed=8,
        blocks_seed=9,
        n_blocks=n_blocks,
    )
    kw.update(overrides)
    return lives, keys, run_blocks(lives, keys, calib, BoundRule(2.0), **kw)


def test_run_blocks_shapes_and_the_t_interval_over_the_block_means() -> None:
    lives, keys, out = _run()
    assert out["n_blocks"] == 4 and out["sizes"] == [6, 6, 6, 6]
    flat = [u for blk in out["blocks"] for u in blk["units"]]
    assert sorted(flat) == sorted(keys)  # every unit in exactly one block
    for blk in out["blocks"]:
        assert blk["units"] == sorted(blk["units"], key=lambda k: int(k.split("/")[1]))
        assert set(blk["arms"]) == {"V2L", "VO", "VR"}
        for arm in blk["arms"].values():
            assert arm["gap"] == pytest.approx(arm["closed"] - arm["open"])
            assert 0.0 <= arm["closed"] <= 1.0 and 0.0 <= arm["open"] <= 1.0
    for name in BLOCK_ARMS:
        gaps = [blk["arms"][name]["gap"] for blk in out["blocks"]]
        iv = out["gap_b"][name]
        assert iv["method"] == "t" and iv["n"] == 4 and iv["alpha"] == 0.05
        assert iv["estimate"] == pytest.approx(sum(gaps) / 4)
        assert iv["low"] <= iv["estimate"] <= iv["high"]


def test_the_open_loop_is_one_method_for_the_three_arms() -> None:
    _, _, out = _run()
    for blk in out["blocks"]:
        opens = {blk["arms"][a]["open"] for a in BLOCK_ARMS}
        assert len(opens) == 1


def test_run_blocks_is_deterministic_and_depends_on_the_blocks_seed() -> None:
    _, _, a = _run()
    _, _, b = _run()
    assert a == b
    _, _, c = _run(blocks_seed=10)
    assert [blk["units"] for blk in c["blocks"]] != [blk["units"] for blk in a["blocks"]]


def test_a_block_learner_sees_only_its_own_lives() -> None:
    """Changing a life in one block does not move the results of the others (own fleet, own
    learner, orders keyed by block)."""
    lives, keys, out = _run()
    # find a unit in block 0 and give it a different trajectory length
    target = int(out["blocks"][0]["units"][0].split("/")[1]) - 1
    changed = list(lives)
    other = random_fleet(np.random.default_rng(555), 1, max_len=18)[0]
    changed[target] = other
    calib = _fleet(30, 101)
    out2 = run_blocks(
        changed,
        keys,
        calib,
        BoundRule(2.0),
        k=3,
        r=2,
        alpha=0.1,
        gamma=0.02,
        window=50,
        stratum_m=5.0,
        calib_seed=7,
        orders_seed=8,
        blocks_seed=9,
        n_blocks=4,
    )
    for b in range(1, 4):
        assert out2["blocks"][b]["arms"] == out["blocks"][b]["arms"]


def test_one_unit_key_per_life_is_required() -> None:
    lives = _fleet(8)
    with pytest.raises(ValueError, match="one unit key per life"):
        run_blocks(
            lives,
            ["FD001/1"],
            _fleet(30, 101),
            BoundRule(2.0),
            k=2,
            r=1,
            alpha=0.1,
            gamma=0.02,
            window=50,
            stratum_m=5.0,
            calib_seed=1,
            orders_seed=2,
            blocks_seed=3,
            n_blocks=2,
        )
