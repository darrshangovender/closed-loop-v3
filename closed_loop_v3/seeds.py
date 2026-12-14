"""Run seeds (docs/adr/0001-design.md, section 2).

Two families of seeds meet in v0.3.

**v0.2's four seeds** (``fit-nominal``, ``fit-shifted``, ``calib-draw``, ``orders``) come from
``closed_loop_v2.seeds.run_seed`` keyed by v0.2's frozen pre-registration hash, read from v0.2's
ledger freeze entry and kept in ``benchmarks/anchors.json``. They are the reason the fits, the
calibration draw and the fleet orders are v0.2's own, so that V1, V2L and V3L reproduce v0.2's
published numbers on the same evaluation units.

**v0.3's three new labels** are ``probes`` (which lives are probes in each order),
``interval-order`` (the order in which the betting interval reads its values) and ``blocks``
(the partition of the evaluation units into ten blocks). They derive from v0.3's own
pre-registration hash:
``sha256("closed-loop-v3/seed/{prereg_sha}/{label}")``, first 8 bytes, big-endian.

``--quick`` uses v0.2's quick key for v0.2's seeds (``closed_loop_v2.seeds.QUICK_KEY``) and the key
``"quick"`` for v0.3's. ``results.json`` records the labels and the kind of key, not the values.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Final

from closed_loop_v2.seeds import QUICK_KEY as V2_QUICK_KEY
from closed_loop_v2.seeds import SEED_LABELS as V2_LABELS
from closed_loop_v2.seeds import run_seed as v2_run_seed

__all__ = [
    "QUICK_KEY",
    "V2_LABELS",
    "V3_LABELS",
    "Seeds",
    "v3_seed",
]

V3_LABELS: Final[tuple[str, ...]] = ("probes", "interval-order", "blocks")
QUICK_KEY: Final[str] = "quick"


def v3_seed(prereg_sha: str, label: str) -> int:
    """The seed for one of v0.3's own labels: first 8 bytes, big-endian, of the keyed SHA-256.

    ``ValueError`` for a label outside ``V3_LABELS`` or an empty key, so that a typing slip cannot
    quietly create a new stream.
    """
    if label not in V3_LABELS:
        raise ValueError(f"unknown seed label {label!r}; v0.3's labels are {list(V3_LABELS)}")
    if not prereg_sha:
        raise ValueError("the pre-registration key must not be empty")
    digest = hashlib.sha256(f"closed-loop-v3/seed/{prereg_sha}/{label}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


@dataclass(frozen=True)
class Seeds:
    """Both families of seeds of one run: the two keys, and the seed of every label.

    ``v2_key`` is v0.2's frozen pre-registration hash (or v0.2's quick key), ``v3_key`` is v0.3's
    own (or ``"quick"``).
    """

    v2_key: str
    v3_key: str

    def __post_init__(self) -> None:
        if not self.v2_key or not self.v3_key:
            raise ValueError("both seed keys must be non-empty")

    @classmethod
    def full(cls, v3_prereg_sha: str, v2_prereg_sha: str) -> Seeds:
        """The seeds of a full run: v0.3's pre-registration hash and v0.2's frozen one."""
        return cls(v2_key=v2_prereg_sha, v3_key=v3_prereg_sha)

    @classmethod
    def quick(cls) -> Seeds:
        """The seeds of ``--quick``: v0.2's quick key for v0.2's labels, ``"quick"`` for v0.3's."""
        return cls(v2_key=V2_QUICK_KEY, v3_key=QUICK_KEY)

    @property
    def is_quick(self) -> bool:
        return self.v3_key == QUICK_KEY and self.v2_key == V2_QUICK_KEY

    def v2(self, label: str) -> int:
        """One of v0.2's four seeds (``closed_loop_v2.seeds.run_seed``)."""
        return v2_run_seed(self.v2_key, label)

    def v3(self, label: str) -> int:
        """One of v0.3's three seeds."""
        return v3_seed(self.v3_key, label)
