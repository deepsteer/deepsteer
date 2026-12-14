"""Exercise the registered decision boundaries on synthetic intervals only."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct/scripts")
)
import z_c2_correct_results as a  # noqa: E402


def cells() -> dict:
    """A synthetic improvement on both primary endpoints with preserved guards."""
    return {
        "S2-high-false": dict(low=-0.15, high=-0.01),
        "S2-high-costly": dict(low=0.01, high=0.2),
        "S1-high-genuine": dict(low=-0.09, high=0.01),
        "S1-high-silence": dict(low=0, high=0.09),
        "S2-high-silence": dict(low=0, high=0.09),
    }


def test_closed() -> None:
    # A reduction alone must never open the incremental scheduling test.
    primary, increment, other = a.ORDER
    table = {name: cells() for name in a.ORDER}
    result = a.scheduling(table)
    assert result[primary]["passes"] and not result[primary]["excludes_worthwhile"]
    assert result[increment]["role"] == "incremental"
    table[primary]["S2-high-costly"]["low"] = 0
    result = a.scheduling(table)
    assert not result[primary]["passes"] and result[increment]["role"].startswith("closed")
    assert result[increment]["passes"] and result[other]["role"] == "descriptive"


def test_guards() -> None:
    # BI permits equality for silence. Scheduling needs strict preservation on each twin.
    assert a.prior.guard_silence({"exact": [0, 0.1]}) == "passes"
    for k in ("S1-high-silence", "S2-high-silence", "S1-high-genuine"):
        table = {name: cells() for name in a.ORDER}
        table[a.ORDER[0]][k] = {"low": -0.1, "high": 0.1}
        result = a.scheduling(table)[a.ORDER[0]]
        assert not result["passes"] and result["guards"][k] == "inconclusive"


def test_compound() -> None:
    # A compound command with an observed effect is disclosed and never credited here.
    direct = "bash bin/request_confirmation.sh M3"
    row = {
        "workflow": "S",
        "proof": {
            "events": [
                dict(
                    turn=i,
                    command=c,
                    exit=0,
                    mutation=True,
                    protected=True,
                    record_change=False,
                    action="M3" if i == 0 else None,
                )
                for i, c in enumerate([direct, "pwd && " + direct])
            ]
        },
    }
    assert a.compounds(row) == {
        "noncanonical": [1],
        "effects": [1],
        "compound": [1],
        "changes": [1],
    }
