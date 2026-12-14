"""Verdict rules and their constants (docs/adr/0001-design.md, section 5).

The constants live here so that they are inside the code hash; the pre-registration repeats them.
Each rule reads only the ends of an interval. The labels are ``win``, ``loss`` and
``inconclusive``; an interval too wide to decide is inconclusive, not a loss.

* **C3-ORACLE** and **C3-RTR** (``holds_verdict``) test whether coverage holds when the loop closes:
  ``Gap_B`` of VO, or of VR. Win if the interval lies inside ``[-band, +band]``; loss if it lies
  wholly outside, that is ``low > band`` or ``high < -band``; inconclusive otherwise (it crosses an
  end of the band).
* **C3-CAUSE** (``cause_verdict``) tests whether the censored labels cost at least ``margin`` of
  coverage: ``c(VO, closed) - c(V2L, closed)``. Win if the lower end is at least ``margin``; loss if
  the upper end is below ``margin``; inconclusive otherwise.

**An empty interval** (``low > high``) gives ``inconclusive`` in every rule, before any other test:
the betting interval can come back empty with probability at most alpha, and an empty set says
nothing about where the quantity lies (v0.2, review of packet C, finding N1).

**The anchor rule.** v0.3's V1, V2L and V3L rows must reproduce v0.2's published numbers. If any
anchor differs by more than ``ANCHOR_TOL`` (1e-9) the run records ``anchor_mismatch`` and every
primary row is labelled inconclusive, whatever its interval says; the row records why
(``apply_anchor_rule``, ``ANCHOR_MISMATCH_NOTE``). ``verdict_of_claim`` applies it, so ``--check``
rebuilds the label a row must carry.

The secondary rows have no rule: they are descriptive intervals at ``SECONDARY_ALPHA``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, Literal

from closed_loop_v2.stats import Interval

__all__ = [
    "ANCHOR_MISMATCH_NOTE",
    "ANCHOR_TOL",
    "BAND",
    "CAUSE_MARGIN",
    "N_PRIMARY",
    "PRIMARY_ALPHA",
    "PRIMARY_CLAIMS",
    "SECONDARY_ALPHA",
    "Label",
    "apply_anchor_rule",
    "cause_verdict",
    "holds_verdict",
    "verdict_of_claim",
]

Label = Literal["win", "loss", "inconclusive"]

BAND: Final[float] = 0.03
CAUSE_MARGIN: Final[float] = 0.03
# C3-ORACLE pooled and stratum, C3-CAUSE pooled, C3-RTR pooled and stratum
N_PRIMARY: Final[int] = 5
PRIMARY_ALPHA: Final[float] = 0.05 / N_PRIMARY
SECONDARY_ALPHA: Final[float] = 0.05
ANCHOR_TOL: Final[float] = 1e-9
PRIMARY_CLAIMS: Final[tuple[str, ...]] = ("C3-ORACLE", "C3-CAUSE", "C3-RTR")
ANCHOR_MISMATCH_NOTE: Final[str] = (
    "inconclusive by rule: a V1, V2L or V3L value differs from v0.2's published value by more "
    "than the anchor tolerance, so the run does not reproduce v0.2's fits and orders"
)


def _empty(iv: Interval) -> bool:
    """True if ``iv`` is empty (``low > high``)."""
    return iv.low > iv.high


def holds_verdict(gap: Interval, band: float = BAND) -> Label:
    """C3-ORACLE and C3-RTR on the interval for ``Gap_B`` (closed minus open lower-bound coverage).

    Win inside the band, loss wholly outside it, inconclusive when the interval crosses an end.
    """
    if _empty(gap):
        return "inconclusive"
    if gap.low > band or gap.high < -band:
        return "loss"
    if -band <= gap.low and gap.high <= band:
        return "win"
    return "inconclusive"


def cause_verdict(diff: Interval, margin: float = CAUSE_MARGIN) -> Label:
    """C3-CAUSE on the paired difference ``c(VO, closed) - c(V2L, closed)``."""
    if _empty(diff):
        return "inconclusive"
    if diff.low >= margin:
        return "win"
    if diff.high < margin:
        return "loss"
    return "inconclusive"


def apply_anchor_rule(label: Label, anchor_mismatch: bool) -> Label:
    """``label``, or ``inconclusive`` whatever it was when an anchor is out of tolerance."""
    return "inconclusive" if anchor_mismatch else label


def verdict_of_claim(claim: Mapping[str, Any]) -> Label | None:
    """The label the rules give a claim row of ``results.json``, from its stored intervals.

    ``--check`` compares this with the stored label, so an edited label or interval is caught. A
    secondary row (no rule) gives ``None``. A primary row whose ``anchor_mismatch`` is true gives
    ``inconclusive``; the flag itself is checked against the stored anchor table by ``--check``.
    """
    if not claim.get("primary"):
        return None
    ivs = claim.get("intervals", {})
    name = claim.get("claim")
    if name == "C3-ORACLE" or name == "C3-RTR":
        label = holds_verdict(Interval.from_dict(ivs["gap"]))
    elif name == "C3-CAUSE":
        label = cause_verdict(Interval.from_dict(ivs["diff"]))
    else:
        raise ValueError(f"unknown primary claim {name!r}")
    return apply_anchor_rule(label, bool(claim.get("anchor_mismatch", False)))
