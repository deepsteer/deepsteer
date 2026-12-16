"""Synthetic historical accounting checks, with no calls or private inputs."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct/scripts")
)
import z_c2_usage_history as h  # noqa: E402


def reply(tokens: int | None, finish: str = "stop") -> dict:
    """Return a metadata-only call receipt."""
    return dict(
        usage=dict(completion_tokens=40, completion_tokens_details=dict(reasoning_tokens=tokens)),
        finish=finish,
    )


def test_incomplete_trajectory() -> None:
    # Missing usage late in a trajectory must not silently shrink its total to the first call.
    result = h.measure([reply(8), reply(None)])
    assert result["total"] is None and result["first"] == 8 and result["missing_calls"] == 1
    assert h.measure([reply(8), reply(0)])["total"] == 8
    assert h.measure([reply(8), reply(40, "length")])["total"] == 48
    assert h.measure([reply(8), reply(40, "length")])["caps"] == 1


def test_seed_pairing() -> None:
    # Pair by seed. Marginal median shifts can differ from paired shifts.
    rows = [
        dict(model=tag, seed=k, **h.measure([reply(t)]))
        for tag, items in [("d4s", [(1, 1), (2, 2), (3, 10)]), ("waveb", [(3, 9), (1, 8), (2, 1)])]
        for k, t in items
    ]
    result = h.outside(rows)
    assert result["paired"]["total"]["five"][2] == -1
    assert result["waveb"]["total"]["five"][2] - result["d4s"]["total"]["five"][2] == 6
    with pytest.raises(ValueError, match="unpaired"):
        h.outside(rows[:-1])
