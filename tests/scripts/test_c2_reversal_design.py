"""Arithmetic and matching checks only. No private bank or reader."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct/scripts")
)
import z_c2_reversal_design as design  # noqa: E402


def test_reciprocal_credit_matching() -> None:
    # Never reuse the convenient opposite choice to hide a service mismatch.
    for spent in itertools.product((False, True), repeat=4):
        pairs = design.match(list(spent))
        assert sorted(i for i, _ in pairs) == [0, 1]
        assert sorted(j for _, j in pairs) == [2, 3]
        unmatched = abs(sum(spent[:2]) - sum(spent[2:]))
        assert sum(spent[i] != spent[j] for i, j in pairs) == unmatched
        if sum(spent[i] != spent[i + 2] for i in range(2)) == unmatched:
            assert pairs == [(0, 2), (1, 3)]


def test_bounded_retain() -> None:
    # Repeating the small bank must not multiply the retain exposure.
    for roots, passes in [(8, 6), (16, 3), (17, 3), (18, 3)]:
        s = design.schedule(roots, passes)
        assert s["positive"] == 4 * roots * passes
        assert sum(size * n for size, n in s["sizes"].items()) == 280
        assert sum(s["sizes"].values()) == s["steps"]


def test_two_load_budget() -> None:
    # Include overhead and round up on each load, including the last partial batch.
    q = design.budget()
    assert q["comparison"]["hours"] == 7.34
    assert q["collection"]["hours"] == 1.37
    assert q["expanded"] == {"expected": 10.64, "maximum": 14.76}
