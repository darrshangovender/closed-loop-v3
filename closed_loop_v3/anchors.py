"""The anchors: v0.2's published numbers that v0.3's V1, V2L and V3L rows must reproduce.

``benchmarks/anchors.json`` is built by ``scripts/make_anchors.py`` from v0.2's tagged
``benchmarks/results.json``, ``ledger.jsonl`` and ``tuned.json``. It stores v0.2's frozen
pre-registration hash (the key of v0.2's four seeds), the ledger head, the SHA-256 of the results
file, the tuned values and design constants, and the anchor numbers, each with the JSON pointer
(RFC 6901) of the number in v0.2's ``results.json`` so that anyone can look it up there.

v0.3's own ``results.json`` has v0.2's layout at those pointers for V1, V2L and V3L, so a full run
compares by resolving each anchor's pointer in its own results (``compare``). A number that is a
list (the final ``alpha_t`` of each order) is reduced by ``min`` or ``max`` first. The registered
rule (``verdicts.ANCHOR_TOL``): if any anchor differs by more than 1e-9, or is missing, the run
records ``anchor_mismatch`` and every primary row is labelled inconclusive.

``anchors.json`` carries ``content_sha256``, a digest of everything else in it, so that an edited
number is found (``anchors_problems``); the freeze also records the file's own hash.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from closed_loop_v3.verdicts import ANCHOR_TOL

__all__ = [
    "ANCHOR_CONDITIONS",
    "ANCHOR_METHODS",
    "SCHEMA",
    "AnchorRow",
    "AnchorsError",
    "anchor_specs",
    "anchors_problems",
    "compare",
    "content_digest",
    "has_mismatch",
    "load_anchors",
    "resolve_pointer",
]

SCHEMA: Final[str] = "closed-loop-v3/anchors/1"
ANCHOR_CONDITIONS: Final[tuple[str, ...]] = ("nominal", "shifted")
ANCHOR_METHODS: Final[tuple[str, ...]] = ("V1", "V2L", "V3L")
_ADAPTIVE: Final[tuple[str, ...]] = ("V2L", "V3L")
_LOOPS: Final[tuple[str, ...]] = ("open", "closed")
_REDUCERS: Final[tuple[str, ...]] = ("min", "max")
REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "schema",
    "source",
    "tuned",
    "design",
    "anchors",
    "content_sha256",
)
SOURCE_KEYS: Final[tuple[str, ...]] = (
    "prereg_sha256",
    "tuned_sha256",
    "manifest_sha256",
    "ledger_head",
    "results_sha256",
)


class AnchorsError(ValueError):
    """``anchors.json`` is missing, unreadable or malformed."""


@dataclass(frozen=True)
class AnchorRow:
    """One anchor against v0.3's own value."""

    id: str
    pointer: str
    reduce: str | None
    v3_value: float | None
    v2_value: float
    difference: float | None
    match: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "pointer": self.pointer,
            "reduce": self.reduce,
            "v3_value": self.v3_value,
            "v2_value": self.v2_value,
            "difference": self.difference,
            "match": self.match,
        }


def anchor_specs() -> list[tuple[str, str, str | None]]:
    """``(id, JSON pointer into results.json, reducer)`` for every anchor, in a fixed order.

    Per condition and method (V1, V2L, V3L): the pooled and the stratum mean of lower-bound
    coverage in each loop, the stratum unit count in each loop, ``Gap_B`` pooled and in the stratum
    with its stratum unit count; and for V2L and V3L the smallest and largest final ``alpha_t``
    over the orders in each loop.
    """
    specs: list[tuple[str, str, str | None]] = []
    for cond in ANCHOR_CONDITIONS:
        base = f"/conditions/{cond}"
        for method in ANCHOR_METHODS:
            for loop in _LOOPS:
                cell = f"{base}/cells/{method}/{loop}"
                specs += [
                    (f"{cond}/{method}/{loop}/pooled_c_lo", f"{cell}/coverage_lo/estimate", None),
                    (
                        f"{cond}/{method}/{loop}/stratum_c_lo",
                        f"{cell}/stratum_coverage_lo/estimate",
                        None,
                    ),
                    (f"{cond}/{method}/{loop}/stratum_units", f"{cell}/stratum_units", None),
                ]
            gap = f"{base}/gap_b/{method}"
            specs += [
                (f"{cond}/{method}/gap_b/pooled", f"{gap}/pooled/estimate", None),
                (f"{cond}/{method}/gap_b/stratum", f"{gap}/stratum/estimate", None),
                (f"{cond}/{method}/gap_b/stratum_units", f"{gap}/stratum_units", None),
            ]
            if method in _ADAPTIVE:
                for loop in _LOOPS:
                    pointer = f"{base}/methods/{method}/final_alpha_t/{loop}"
                    specs += [
                        (f"{cond}/{method}/{loop}/final_alpha_t_min", pointer, "min"),
                        (f"{cond}/{method}/{loop}/final_alpha_t_max", pointer, "max"),
                    ]
    return specs


# ----------------------------------------------------------------------------- pointers


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """The value at an RFC 6901 JSON pointer in ``doc``; ``KeyError`` if it is not there."""
    if pointer == "":
        return doc
    if not pointer.startswith("/"):
        raise KeyError(f"not a JSON pointer: {pointer!r}")
    node = doc
    for raw in pointer[1:].split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, Mapping):
            if token not in node:
                raise KeyError(f"{pointer}: no key {token!r}")
            node = node[token]
        elif isinstance(node, Sequence) and not isinstance(node, str):
            try:
                node = node[int(token)]
            except (ValueError, IndexError):
                raise KeyError(f"{pointer}: no item {token!r}") from None
        else:
            raise KeyError(f"{pointer}: cannot step into {type(node).__name__}")
    return node


def _number(value: Any) -> float | None:
    """A stored number as a float (``"inf"`` too); ``None`` for null, a bool or text."""
    if value is None or isinstance(value, bool):
        return None
    if value == "inf":
        return math.inf
    if value == "-inf":
        return -math.inf
    if isinstance(value, (int, float)):
        return float(value)
    return None


def anchor_value(doc: Any, pointer: str, reduce: str | None) -> float | None:
    """The number at ``pointer`` in a results document, or ``None`` if it is not a number there.

    With a reducer the pointer names a list of numbers, and the result is its minimum or maximum;
    an empty or partly missing list gives ``None``.
    """
    try:
        raw = resolve_pointer(doc, pointer)
    except KeyError:
        return None
    if reduce is None:
        return _number(raw)
    if reduce not in _REDUCERS:
        raise ValueError(f"unknown reducer {reduce!r}")
    if not isinstance(raw, list) or not raw:
        return None
    nums = [_number(v) for v in raw]
    if any(v is None for v in nums):
        return None
    values = [v for v in nums if v is not None]
    return min(values) if reduce == "min" else max(values)


# ----------------------------------------------------------------------------- the document


def content_digest(doc: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of ``doc`` without its ``content_sha256`` key."""
    body = {k: v for k, v in doc.items() if k != "content_sha256"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def load_anchors(path: Path) -> dict[str, Any]:
    """Read ``anchors.json``; ``AnchorsError`` if it is missing, not an object or not the schema."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise AnchorsError(f"cannot read {Path(path).name}: {exc}") from exc
    except ValueError as exc:
        raise AnchorsError(f"{Path(path).name} is not valid JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise AnchorsError(f"{Path(path).name} must hold a JSON object")
    problems = _shape_problems(doc)
    if problems:
        raise AnchorsError(f"{Path(path).name}: {'; '.join(problems)}")
    return doc


def _shape_problems(doc: Mapping[str, Any]) -> list[str]:
    problems = [f"missing key {k!r}" for k in REQUIRED_KEYS if k not in doc]
    if problems:
        return problems
    if doc["schema"] != SCHEMA:
        problems.append(f"schema is {doc['schema']!r}, not {SCHEMA!r}")
    source = doc["source"]
    if not isinstance(source, dict):
        problems.append("'source' must be an object")
    else:
        problems += [f"source lacks {k!r}" for k in SOURCE_KEYS if not source.get(k)]
    for key in ("tuned", "design"):
        if not isinstance(doc[key], dict):
            problems.append(f"{key!r} must be an object")
    anchors = doc["anchors"]
    if not isinstance(anchors, list) or not anchors:
        problems.append("'anchors' must be a non-empty list")
        return problems
    for i, a in enumerate(anchors):
        if not isinstance(a, dict) or not {"id", "pointer", "value"} <= set(a):
            problems.append(f"anchor {i} needs id, pointer and value")
        elif _number(a["value"]) is None or not math.isfinite(float(a["value"])):
            problems.append(f"anchor {a['id']!r} has no finite value")
        elif a.get("reduce") not in (None, *_REDUCERS):
            problems.append(f"anchor {a['id']!r} has an unknown reducer")
    return problems


def anchors_problems(doc: Mapping[str, Any], manifest_sha256: str | None) -> list[str]:
    """Why ``doc`` cannot be frozen: shape, the content digest, the manifest hash it records and
    the anchor set (every spec of ``anchor_specs`` present once, with its pointer and reducer)."""
    problems = _shape_problems(doc)
    if problems:
        return problems
    if doc["content_sha256"] != content_digest(doc):
        problems.append("content_sha256 is not the digest of the file's content: it was edited")
    recorded = doc["source"].get("manifest_sha256")
    if manifest_sha256 is None:
        problems.append("the data manifest is missing, so its hash cannot be compared")
    elif recorded != manifest_sha256:
        problems.append("source.manifest_sha256 is not the hash of data/MANIFEST.json")
    have = {a["id"]: (a["pointer"], a.get("reduce")) for a in doc["anchors"]}
    if len(have) != len(doc["anchors"]):
        problems.append("an anchor id is repeated")
    want = {i: (p, r) for i, p, r in anchor_specs()}
    if have != want:
        missing = sorted(set(want) - set(have))
        extra = sorted(set(have) - set(want))
        wrong = sorted(i for i in set(have) & set(want) if have[i] != want[i])
        problems.append(
            f"the anchor set is not the registered one (missing {missing[:3]}, "
            f"unexpected {extra[:3]}, wrong pointer {wrong[:3]})"
        )
    return problems


# ----------------------------------------------------------------------------- the comparison


def compare(results: Any, doc: Mapping[str, Any]) -> list[AnchorRow]:
    """Every anchor of ``doc`` against the number at its pointer in ``results``.

    ``match`` is ``abs(difference) <= ANCHOR_TOL``; a number missing from ``results`` (or not
    finite) is a mismatch with no difference.
    """
    rows = []
    for a in doc["anchors"]:
        v2 = float(a["value"])
        reduce = a.get("reduce")
        v3 = anchor_value(results, a["pointer"], reduce)
        if v3 is None or not math.isfinite(v3):
            rows.append(AnchorRow(a["id"], a["pointer"], reduce, None, v2, None, False))
            continue
        diff = v3 - v2
        rows.append(AnchorRow(a["id"], a["pointer"], reduce, v3, v2, diff, abs(diff) <= ANCHOR_TOL))
    return rows


def has_mismatch(rows: Sequence[AnchorRow | Mapping[str, Any]]) -> bool:
    """True if any row is out of tolerance (and so every primary row is inconclusive).

    No rows at all is a mismatch: nothing was compared.
    """
    if not rows:
        return True
    return any(not (r.match if isinstance(r, AnchorRow) else r["match"]) for r in rows)
