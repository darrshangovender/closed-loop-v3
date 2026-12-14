#!/usr/bin/env python3
"""Build ``benchmarks/anchors.json`` from closed-loop v0.2's tagged files.

    python scripts/make_anchors.py --v2 PATH_TO_CLOSED_LOOP_V2_CHECKOUT [--out PATH]

C-MAPSS is simulated by NASA's C-MAPSS engine model, not field data. This script reads only v0.2's
published output (``benchmarks/results.json``, ``benchmarks/ledger.jsonl``,
``benchmarks/tuned.json`` and, if present, ``docs/PREREGISTRATION.md``); it reads no data file and
no held-out unit.

Before it writes anything it checks v0.2's records against each other: the ledger chain verifies
(v0.1's ``Ledger``), there is exactly one ``freeze`` and one ``full`` entry, ``results.json`` has
the SHA-256 the ``full`` entry recorded, ``tuned.json`` the one the freeze recorded, and the
pre-registration (when the checkout has it) the hash the freeze recorded. Then it stores:

* ``source``: v0.2's frozen pre-registration hash (the key of v0.2's four seeds), the ledger head,
  the results file's SHA-256, ``tuned.json``'s and the data manifest's hashes, v0.2's code hash,
  the library versions of its freeze and the times of its freeze and full run;
* ``tuned`` and ``design``: v0.2's tuned values and design constants (v0.3 tunes nothing);
* ``anchors``: for every spec of ``closed_loop_v3.anchors.anchor_specs`` its id, its JSON pointer
  into v0.2's ``results.json``, its reducer and v0.2's value;
* ``content_sha256``: a digest of everything above, so an edited number is found.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:  # run as a script from a source checkout
    sys.path.insert(0, str(REPO))

from closed_loop.audit.ledger import Ledger, LedgerError  # noqa: E402
from closed_loop.audit.prereg import file_sha256, prereg_sha256  # noqa: E402

from closed_loop_v3.anchors import (  # noqa: E402
    SCHEMA,
    anchor_specs,
    anchor_value,
    content_digest,
)

OUT = REPO / "benchmarks" / "anchors.json"
DESIGN_KEYS = ("k", "r", "stratum_m", "alpha", "gamma", "aci_window", "vw_steps", "n_folds")


class AnchorBuildError(RuntimeError):
    """v0.2's files do not agree with each other, or a number is missing."""


def build_anchors(v2: Path) -> dict[str, Any]:
    """The anchors document for the v0.2 checkout at ``v2`` (see the module docstring)."""
    ledger_path = v2 / "benchmarks" / "ledger.jsonl"
    results_path = v2 / "benchmarks" / "results.json"
    tuned_path = v2 / "benchmarks" / "tuned.json"
    for p in (ledger_path, results_path, tuned_path):
        if not p.is_file():
            raise AnchorBuildError(f"{p} does not exist")
    ledger = Ledger(ledger_path)
    try:
        entries = ledger.entries()
        head = ledger.head()
    except LedgerError as exc:
        raise AnchorBuildError(f"v0.2's ledger does not verify: {exc}") from exc
    freezes = [e for e in entries if e["kind"] == "freeze"]
    fulls = [e for e in entries if e["kind"] == "full"]
    if len(freezes) != 1 or len(fulls) != 1:
        raise AnchorBuildError(
            f"expected one freeze and one full entry, found {len(freezes)} and {len(fulls)}"
        )
    freeze, full = freezes[0], fulls[0]
    if file_sha256(results_path) != full.get("results_sha256"):
        raise AnchorBuildError("results.json is not the file the full entry recorded")
    if file_sha256(tuned_path) != freeze.get("tuned_sha256"):
        raise AnchorBuildError("tuned.json is not the file the freeze recorded")
    prereg = v2 / "docs" / "PREREGISTRATION.md"
    if prereg.is_file() and prereg_sha256(prereg) != freeze.get("prereg_sha256"):
        raise AnchorBuildError("PREREGISTRATION.md is not the document the freeze recorded")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    tuned = json.loads(tuned_path.read_text(encoding="utf-8"))
    design = {k: freeze["design"][k] for k in DESIGN_KEYS}
    if any(results["design"].get(k) != design[k] for k in DESIGN_KEYS):
        raise AnchorBuildError("the freeze's design differs from the design in results.json")
    anchors = []
    for anchor_id, pointer, reduce in anchor_specs():
        value = anchor_value(results, pointer, reduce)
        if value is None:
            raise AnchorBuildError(f"{anchor_id}: no number at {pointer} in v0.2's results.json")
        anchors.append({"id": anchor_id, "pointer": pointer, "reduce": reduce, "value": value})
    doc: dict[str, Any] = {
        "schema": SCHEMA,
        "source": {
            "repository": "closed-loop-v2",
            "tag": "v0.2.0",
            "prereg_sha256": freeze["prereg_sha256"],
            "tuned_sha256": freeze["tuned_sha256"],
            "manifest_sha256": freeze["manifest_sha256"],
            "code_sha256": freeze["code_sha256"],
            "ledger_head": head,
            "ledger_entries": len(entries),
            "results_sha256": full["results_sha256"],
            "full_run_number": full.get("run_number"),
            "freeze_utc": freeze["utc"],
            "full_run_utc": full["utc"],
            "versions": freeze["versions"],
        },
        "tuned": {
            "estimator": tuned["estimator"],
            "h": tuned["h"],
            "stratum_m": tuned["stratum_m"],
        },
        "design": design,
        "anchors": anchors,
    }
    doc["content_sha256"] = content_digest(doc)
    return doc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build benchmarks/anchors.json from v0.2's files.")
    parser.add_argument(
        "--v2", type=Path, required=True, help="a checkout of closed-loop-v2 at v0.2.0"
    )
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    try:
        doc = build_anchors(args.v2.resolve())
    except (AnchorBuildError, OSError, ValueError, KeyError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(doc, indent=1) + "\n").encode("utf-8"))
    print(
        f"wrote {args.out.name}: {len(doc['anchors'])} anchors, "
        f"content {doc['content_sha256'][:16]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
