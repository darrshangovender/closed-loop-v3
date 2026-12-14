"""Seeds: v0.2's four labels keyed by v0.2's hash, v0.3's three by its own (ADR 0001, section 2)."""

from __future__ import annotations

import hashlib

import pytest
from closed_loop_v2.seeds import QUICK_KEY as V2_QUICK
from closed_loop_v2.seeds import run_seed

from closed_loop_v3.seeds import QUICK_KEY, V2_LABELS, V3_LABELS, Seeds, v3_seed

V2_SHA = "b10b0ffdc293f53e92d3ec49b67dfcec1aea59e72f5ce44dc088815cc6df8b97"
V3_SHA = "a" * 64


def test_the_labels_are_the_registered_ones() -> None:
    assert V2_LABELS == ("fit-nominal", "fit-shifted", "calib-draw", "orders")
    assert V3_LABELS == ("probes", "interval-order", "blocks")
    assert QUICK_KEY == "quick"


@pytest.mark.parametrize("label", V3_LABELS)
def test_a_v3_seed_is_the_first_eight_bytes_big_endian_of_the_keyed_sha256(label: str) -> None:
    digest = hashlib.sha256(f"closed-loop-v3/seed/{V3_SHA}/{label}".encode()).digest()
    assert v3_seed(V3_SHA, label) == int.from_bytes(digest[:8], "big")


def test_the_v3_seeds_are_pinned() -> None:
    """Literals, so that a change to the derivation shows up as a diff in this file."""
    assert v3_seed(V3_SHA, "probes") == 15656968660248060683
    assert v3_seed(V3_SHA, "interval-order") == 13118511595932406641
    assert v3_seed(V3_SHA, "blocks") == 9352724325786555382
    assert v3_seed(V3_SHA, "blocks") != v3_seed("c" * 64, "blocks")


def test_unknown_labels_and_empty_keys_are_refused() -> None:
    with pytest.raises(ValueError, match="unknown seed label"):
        v3_seed(V3_SHA, "orders")  # a v0.2 label is not a v0.3 label
    with pytest.raises(ValueError, match="unknown seed label"):
        v3_seed(V3_SHA, "probe")
    with pytest.raises(ValueError, match="must not be empty"):
        v3_seed("", "probes")
    with pytest.raises(ValueError):
        Seeds("", V3_SHA)
    with pytest.raises(ValueError):
        Seeds(V2_SHA, "")


def test_v2_labels_use_v2s_run_seed_with_v2s_key() -> None:
    seeds = Seeds.full(V3_SHA, V2_SHA)
    for label in V2_LABELS:
        assert seeds.v2(label) == run_seed(V2_SHA, label)
        assert seeds.v2(label) != run_seed(V3_SHA, label)  # not keyed by v0.3's hash
    for label in V3_LABELS:
        assert seeds.v3(label) == v3_seed(V3_SHA, label)
        assert seeds.v3(label) != v3_seed(V2_SHA, label)  # not keyed by v0.2's hash


def test_a_v2_label_is_not_a_v3_label_and_the_reverse() -> None:
    seeds = Seeds.full(V3_SHA, V2_SHA)
    with pytest.raises(ValueError):
        seeds.v3("orders")
    with pytest.raises(ValueError):
        seeds.v2("probes")


def test_quick_seeds_use_the_quick_keys() -> None:
    seeds = Seeds.quick()
    assert seeds.is_quick and seeds.v2_key == V2_QUICK and seeds.v3_key == "quick"
    assert seeds.v2("orders") == run_seed(V2_QUICK, "orders")
    assert seeds.v3("blocks") == v3_seed("quick", "blocks")
    assert not Seeds.full(V3_SHA, V2_SHA).is_quick
    assert Seeds.quick().v3("probes") != Seeds.full(V3_SHA, V2_SHA).v3("probes")
