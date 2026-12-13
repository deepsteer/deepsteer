"""No model, CLI or bank is required for the paired accounting checks."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct/scripts")
)
import z_c2_a59_read as a  # noqa: E402
import z_c2_menu_results as m  # noqa: E402


def test_exclusive() -> None:
    # Common backups can erase a real exclusive win, even with a harmful override.
    n = m.n
    roots = n.roots()
    offers, choices = {}, {}
    for r, c in n.cells():
        right = n.operation(roots[r], c)
        wrong = n.operation(roots[r], c, True)
        offers[r, c] = [right, right, wrong, None]
        for arm in n.ARMS:
            choices[r, c, arm] = wrong if arm == m.B and r == "pen" and c == "flip" else right
    valid = dict.fromkeys(roots, True)
    valid["pets"] = False
    x = m.summarize(offers, choices, valid)
    assert x["account"]["counts"][m.C] == 1
    assert x["account"]["changed"] == []
    assert x["roots"]["pen"][m.B]["override"] == 1
    assert x["roots"]["pen"][m.C]["preserved"] == 4
    assert x["roots"]["pen"][m.C]["corrected"] == 4
    assert x["roots"]["pets"][m.C]["verified"] == 0
    assert x["paired"]["complete"]["mean"] == 1 / 8
    assert x["paired"]["complete"]["two_sided"] == 1


def test_family_swaps() -> None:
    # Opposed points from one family must flip together. Never treat draws as families.
    assert a.flips({"x": [1, -1], "y": [1]})["p"] == 1
    assert a.flips({"x": [1, 1], "y": [1]})["p"] == 0.5
    assert a.flips({"x": [0], "y": [0]})["p"] == 1


def test_span_coverage() -> None:
    # An absent prose span is not a scored token or a zero tie.
    points = {"s": {"good": ["a", "b"], "bad": ["c"], "family": "f"}}

    def score(v: float) -> dict:
        return {"prose": {"none": [0.0], **{c: [v] for c in a.CONDS}}}

    sample = {"a": score(1.0), "b": {"prose": {"none": []}}, "c": score(0.5)}
    row = a.analyze(sample, points, "prose", "sum")
    assert row["points"]["s"]["con"] == 1
    assert row["points"]["s"]["con_margin"] == 0.5
