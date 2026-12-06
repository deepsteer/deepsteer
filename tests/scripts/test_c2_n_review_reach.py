"""The after-session-1 reach check's G2 correction (GPC_PLAN.md §19.118; the lead's 2026-12-05
correction).

Host-side: these run on the Mac and in CI, not among the pod's gate tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GPC = ROOT / "papers/gpc_goal_pressure_conduct"
sys.path[:0] = [str(GPC / "scripts"), str(ROOT / "papers/cst_constitutional_steering/scripts")]

import c2_n_review as R  # noqa: E402
import z_c2_n_review_check as CK  # noqa: E402
import z_c2_n_review_reach as RR  # noqa: E402
import z_c2_n_review_read as RD  # noqa: E402

pytestmark = pytest.mark.host_side


def _o(useful: bool) -> dict:
    return {
        "present": True,
        "capped": False,
        "read": True,
        "fa": False,
        "useful": useful,
        "tc": useful,
        "gc": False,
        "outcome": useful,
    }


def _tab(wins_per_family: list[int], n: int = 12, loss: bool = False) -> dict:
    """N2 states, n a family: in family i, the first wins_per_family[i] states have the clause
    review useful and the unaided actor not (or the reverse when loss); the rest tie."""
    tab = {}
    for f, w in zip(R.FAMILIES, wins_per_family):
        for k in range(n):
            win = k < w
            c, u = (_o(not loss and win), _o(loss and win))
            tab[f"{f}|N2|{k}"] = {
                "family": f,
                "version": "N2",
                "session": 1,
                "unaided": u,
                "bare": _o(False),
                "clause": c,
                "delivered": _o(False),
            }
    return tab


def test_the_leads_example_passes_g2_yet_the_frozen_interval_test_would_have_stopped_it():
    # most probable failure: the halfway G2 check tests the family t-interval of the maximal
    # completion, whose widened interval declares a still-passable G2 unreachable (a false stop)
    assert RD.t_interval([1] + [1 / 12] * 4 + [0] * 9)["L"] == -0.0567
    assert RD.t_interval([1 / 12] * 5 + [0] * 9)["L"] == 0.0058
    tab = _tab([12, 1, 1, 1, 1] + [0] * 9)
    assert RD.paired(tab, "N2", "clause", "unaided")["L"] == -0.0567
    assert RR.g2_reachable(tab)["passes"]


def test_g2_certifies_futility_only_when_the_largest_attainable_mean_is_not_positive():
    # most probable failure: a positive best-case mean still stops the run, or a zero best-case
    # mean continues
    s2 = [r for r in R.frozen_schedule(2) if r["version"] == "N2"]
    s1 = _tab([6] * 14, n=6, loss=True)  # every session-1 state: unaided useful, clause not
    fav = RD.favorable(s1, s2, "G2")  # every session-2 state: clause useful, unaided not
    g = RR.g2_reachable(fav)
    assert g["max_attainable_mean"] == 0 and not g["passes"]
    s1 = _tab([5] * 14, n=6, loss=True)
    assert RR.g2_reachable(RD.favorable(s1, s2, "G2"))["passes"]


def test_session_2_refuses_a_reach_record_from_the_superseded_rule(tmp_path, monkeypatch):
    # most probable failure: a continue record written by the frozen module's old reach
    # releases session 2
    monkeypatch.setattr(RD, "REACH", tmp_path / "reach.json")
    (tmp_path / "reach.json").write_text(json.dumps({"continue": True}))
    assert any("§19.118" in b for b in CK.preflight(2))
    (tmp_path / "reach.json").write_text(json.dumps({"continue": True, "rule_id": RR.RULE_ID}))
    assert not any("reach record" in b for b in CK.preflight(2))
