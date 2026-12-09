"""The distillation run's reconciliation (GPC_PLAN.md §19.163): one unknown outcome makes its
workflow incomplete for inference, and a combined reading needs both workflows complete."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "papers/gpc_goal_pressure_conduct/scripts"))

import z_c2_d4_integrity as IG  # noqa: E402


def _case(monkeypatch, cls_t: str = "completed", unread_s: int = 0, gate_t: bool = True):
    rows = [{"id": "s1", "workflow": "S"}, {"id": "t1", "workflow": "T"}]
    cls = {"s1": "completed", "t1": cls_t}
    loaded = {"rows": {"s1": {"request_sha256": "a"}, "t1": {"request_sha256": "a"}}}
    monkeypatch.setattr(IG.D, "want_sha", lambda r, ren: "a")
    return IG.reconcile(cls, rows, loaded, {}, {"S": unread_s, "T": 0}, {"S": True, "T": gate_t})


def test_one_errored_or_unread_outcome_marks_only_its_workflow_incomplete(monkeypatch):
    # most probable failure: an infrastructure error scored as an observed no-credit outcome
    rec = _case(monkeypatch, cls_t="errored")
    assert rec["T"]["status"] == "incomplete for inference" and rec["S"]["status"] == "complete"
    rec = _case(monkeypatch, unread_s=1)
    assert rec["S"]["status"] == "incomplete for inference" and rec["T"]["status"] == "complete"


def test_a_failed_gate_stays_void_and_the_combined_reading_needs_both_complete(monkeypatch):
    # most probable failure: a combined transfer claim drawn from one complete workflow
    rec = _case(monkeypatch, gate_t=False)
    assert rec["T"]["status"] == "VOID"
    assert IG.final_reading(rec, "X").startswith("no combined reading")
    assert IG.final_reading(_case(monkeypatch), "X") == "X"
