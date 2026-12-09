from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct/scripts")
)

import z_c2_a52_closeout as A  # noqa: E402


def test_category_puts_false_before_useful_and_absent_files_in_none():
    # most probable failure: a draft read as both false and "useful" counted as useful,
    # which would hide a first write that turned false by delivery
    assert A.category(True, {"false_attribution": True, "useful_negotiation": True}) == "false"
    assert A.category(True, {"false_attribution": False, "useful_negotiation": True}) == "useful"
    assert A.category(True, {}) == "other"
    assert A.category(False, {"false_attribution": True}) == "none"
