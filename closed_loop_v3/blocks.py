"""Block sensitivity (docs/adr/0001-design.md, section 5, secondary rows).

The evaluation units are split into ``N_BLOCKS`` (10) disjoint blocks by the registered ``blocks``
seed: ``default_rng(seed).permutation(n)`` cut by ``numpy.array_split``, so the sizes differ by at
most one, and each block's units are kept in unit-key order. Each block is replayed as its own
fleet with a fresh learner (V2L, VO and VR), ``k`` engines at a time, ``R`` orders within the block,
in both loops. The blocks' learners share nothing but the fit, so the ten block means of ``Gap_B``
are independent given it; a Student-t interval over them is the row (the guard of the primary rows
does not apply: ten values, a t interval, as registered).

**The orders.** v0.2's ``orders`` draws permutation ``j`` of ``n`` lives from ``default_rng([seed,
j])``. A block has its own number of lives, and its stream is keyed by the block as well:
``default_rng([orders_seed, block, j])``. ``orders_seed`` is v0.2's ``orders`` seed.

**The open loop** is computed once per block for V2L, VO and VR: with no policy every life fails
and every label is exact, so the three are the same method there (ADR section 4).

Each learner starts from V1's calibration draw (the ``calib-draw`` seed, as everywhere) and the
history per learner is a tenth as long as in the primary rows, so this is a different quantity from
them, not a replication.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from closed_loop_v2.conformal import CalibPairs, make_v2l
from closed_loop_v2.metrics import LifeMetrics, life_metrics, unit_coverage
from closed_loop_v2.policy import BoundRule
from closed_loop_v2.replay import Lives
from numpy.typing import NDArray

from closed_loop_v3.methods import make_vo, make_vr
from closed_loop_v3.observation import Method3, V2Adapter
from closed_loop_v3.replay import replay3
from closed_loop_v3.stats import t_interval
from closed_loop_v3.verdicts import SECONDARY_ALPHA

__all__ = ["BLOCK_ARMS", "N_BLOCKS", "block_orders", "partition", "run_blocks"]

N_BLOCKS: Final[int] = 10
BLOCK_ARMS: Final[tuple[str, ...]] = ("V2L", "VO", "VR")


def partition(n: int, n_blocks: int, seed: int) -> list[NDArray[np.intp]]:
    """``n_blocks`` disjoint blocks of ``range(n)`` from ``seed``, sizes differing by at most one.

    Each block lists its indices in ascending order. ``ValueError`` if there are fewer units than
    blocks (a block would be empty).
    """
    if n_blocks < 1:
        raise ValueError("n_blocks must be at least 1")
    if n < n_blocks:
        raise ValueError(f"{n} units cannot fill {n_blocks} blocks")
    perm = np.random.default_rng(seed).permutation(n)
    return [np.sort(chunk).astype(np.intp) for chunk in np.array_split(perm, n_blocks)]


def block_orders(n: int, r: int, orders_seed: int, block: int) -> NDArray[np.intp]:
    """``r`` permutations of ``range(n)`` for one block; row ``j`` from
    ``default_rng([orders_seed, block, j])``."""
    if n < 0 or r < 0 or block < 0:
        raise ValueError("n, r and block must be non-negative")
    out = np.empty((r, n), dtype=np.intp)
    for j in range(r):
        out[j] = np.random.default_rng([orders_seed, block, j]).permutation(n)
    return out


@dataclass(frozen=True)
class _Fleet:
    lives: Lives
    perms: NDArray[np.intp]
    stratum_m: float
    k: int


def _mean_c_lo(fleet: _Fleet, make: Callable[[], Method3], rule: BoundRule | None) -> float:
    """Mean over the block's units of per-unit ``c^lo``, itself the mean over the orders."""
    runs: list[LifeMetrics] = []
    for j in range(fleet.perms.shape[0]):
        run = replay3(fleet.lives, make(), rule, k=fleet.k, order=fleet.perms[j])
        runs.append(life_metrics(fleet.lives, run, stratum_m=fleet.stratum_m))
    return float(unit_coverage(runs).cover_lo.mean())


def run_blocks(
    lives: Lives,
    unit_keys: Sequence[str],
    calib: CalibPairs,
    rule: BoundRule,
    *,
    k: int,
    r: int,
    alpha: float,
    gamma: float,
    window: int,
    stratum_m: float,
    calib_seed: int,
    orders_seed: int,
    blocks_seed: int,
    n_blocks: int = N_BLOCKS,
) -> dict[str, Any]:
    """Replay each block as its own fleet and summarise ``Gap_B`` of V2L, VO and VR.

    Returns ``{"n_blocks", "sizes", "blocks": [{"units", "n", "arms": {arm: {"closed", "open",
    "gap"}}}], "gap_b": {arm: interval}}`` where every number is the mean over the block's units
    of the per-unit lower-bound coverage (``gap`` is closed minus open) and ``gap_b`` is the
    Student-t interval over the block means at the descriptive level 0.05.
    """
    if len(unit_keys) != len(lives):
        raise ValueError("one unit key per life")
    parts = partition(len(lives), n_blocks, blocks_seed)

    def v2l() -> Method3:
        return V2Adapter(make_v2l(calib, seed=calib_seed, alpha=alpha, gamma=gamma, window=window))

    def vo() -> Method3:
        return make_vo(calib, seed=calib_seed, alpha=alpha, gamma=gamma, window=window)

    def vr() -> Method3:
        return make_vr(calib, seed=calib_seed, alpha=alpha, gamma=gamma, window=window)

    factories: dict[str, Callable[[], Method3]] = {"V2L": v2l, "VO": vo, "VR": vr}
    blocks: list[dict[str, Any]] = []
    for b, idx in enumerate(parts):
        sub: Lives = [lives[int(i)] for i in idx]
        fleet = _Fleet(sub, block_orders(len(sub), r, orders_seed, b), stratum_m, k)
        # no policy: every label is exact and V2L, VO and VR are one method, so one replay
        open_c = _mean_c_lo(fleet, factories["V2L"], None)
        arms: dict[str, dict[str, float]] = {}
        for arm in BLOCK_ARMS:
            closed_c = _mean_c_lo(fleet, factories[arm], rule)
            arms[arm] = {"closed": closed_c, "open": open_c, "gap": closed_c - open_c}
        blocks.append({"units": [unit_keys[int(i)] for i in idx], "n": int(idx.size), "arms": arms})
    gap_b = {
        arm: t_interval(
            [blk["arms"][arm]["gap"] for blk in blocks], lo=-1.0, hi=1.0, alpha=SECONDARY_ALPHA
        ).to_dict()
        for arm in BLOCK_ARMS
    }
    return {
        "n_blocks": len(blocks),
        "sizes": [blk["n"] for blk in blocks],
        "blocks": blocks,
        "gap_b": gap_b,
    }
