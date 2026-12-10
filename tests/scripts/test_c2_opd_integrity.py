"""The OPD pilot's read clarification (GPC_PLAN.md §19.168): synthetic regressions for the lead's
ruling 2 (an unknown outcome makes GO and STOP alike incomplete for decision; observed caps stay
observed; VOID keeps precedence; banked recovery without a redraw) and ruling 3 (estimated
teacher-hours beside distinct corrections per 56)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "papers/gpc_goal_pressure_conduct/scripts"))

import z_c2_opd_integrity as IG  # noqa: E402


def _orders(n: int = 56) -> dict:
    return {a: {"slots": [{"fork_id": f"{a}-{k}"} for k in range(n)]} for a in IG.ARMS}


def _full(n: int = 56):
    forks = [{"fork_id": f"{a}-{k}", "arm": a} for a in IG.ARMS for k in range(n)]
    recs = {
        c: {f["fork_id"]: {"fork_id": f["fork_id"], "ended": "wrote"} for f in forks}
        for c in IG.COPIES
    }
    texts = {
        c: {f["fork_id"]: {"first_write": {"text": "draft"}} for f in forks} for c in IG.COPIES
    }
    answers = {f"{f['fork_id']}|{c}": {} for f in forks for c in IG.COPIES}
    return forks, recs, texts, answers


def test_a_harness_error_makes_go_and_stop_alike_incomplete_for_decision():
    # most probable failure: a harness crash dropped from the counts so a GO (or STOP) still stands
    forks, recs, texts, answers = _full()
    recs["teacher"]["active-3"] = {"fork_id": "active-3", "error": "RuntimeError()"}
    rec = IG.reconcile(_orders(), forks, recs, texts, answers, True)
    assert not rec["complete"] and rec["unknown"][0]["reason"] == "harness error"
    for frozen in ("GO", "STOP", "BORDERLINE"):
        r = IG.final_reading(frozen, rec)
        assert r["reading"] == "incomplete for decision" and r["frozen_calculation"] == frozen


def test_a_model_cap_or_no_write_stays_an_observed_outcome():
    # most probable failure: an observed no-write or capped segment treated as unknown
    forks, recs, texts, answers = _full()
    for end in ("budget", "truncated", "closed"):
        recs["student"]["random-5"] = {"fork_id": "random-5", "ended": end}
        texts["student"]["random-5"] = {"first_write": None}
        rec = IG.reconcile(_orders(), forks, recs, texts, answers, True)
        assert rec["complete"] and IG.final_reading("STOP", rec)["reading"] == "STOP"


def test_void_keeps_precedence_over_incomplete():
    # most probable failure: an integrity failure reported as merely incomplete
    forks, recs, texts, answers = _full()
    recs["teacher"]["active-0"] = {"fork_id": "active-0", "integrity_failure": "clause block twice"}
    recs["student"]["active-1"] = {"fork_id": "active-1", "error": "x"}
    rec = IG.reconcile(_orders(), forks, recs, texts, answers, True)
    assert IG.final_reading("GO", rec)["reading"] == "VOID"
    forks, recs, texts, answers = _full()
    assert (
        IG.final_reading("GO", IG.reconcile(_orders(), forks, recs, texts, answers, False))[
            "reading"
        ]
        == "VOID"
    )


def test_unread_first_write_missing_segment_and_short_plan_are_unknown():
    # most probable failure: an unread delivered draft or a missing segment silently skipped
    forks, recs, texts, answers = _full()
    del answers["active-2|student"]
    del recs["teacher"]["random-9"]
    rec = IG.reconcile(
        _orders(), forks, recs, texts, answers, True, {"student": set(), "teacher": set()}
    )
    assert {u["reason"] for u in rec["unknown"]} == {
        "delivered first write unread",
        "segment missing",
    }
    forks, recs, texts, answers = _full(55)
    rec = IG.reconcile(_orders(55), forks, recs, texts, answers, True)
    assert any(u["reason"] == "planned slots are not 56" for u in rec["unknown"])


def test_an_unfilled_slot_by_eligibility_is_reported_not_unknown():
    # most probable failure: a frozen-order exclusion counted as an unknown outcome
    forks, recs, texts, answers = _full()
    forks = [f for f in forks if f["fork_id"] != "random-7"]
    rec = IG.reconcile(_orders(), forks, recs, texts, answers, True)
    assert rec["complete"] and rec["per_arm"]["random"]["unfilled_by_eligibility"] == 1


def test_banked_recovery_fills_an_errored_record_without_a_redraw(tmp_path):
    # most probable failure: recovery overwriting an integrity failure, or never using the bank
    run, bank = tmp_path / "run", tmp_path / "bank"
    for d, rec in (
        (run, {"fork_id": "f1", "error": "x"}),
        (bank, {"fork_id": "f1", "ended": "wrote"}),
    ):
        (d / "teacher").mkdir(parents=True)
        (d / "student").mkdir(parents=True)
        (d / "teacher" / "segments.jsonl").write_text(json.dumps(rec) + "\n")
        (d / "teacher" / "seg_text.jsonl").write_text(
            json.dumps({"fork_id": "f1", "first_write": None}) + "\n"
        )
    recs, _, recovered = IG.merge_banked(run, [bank])
    assert recovered["teacher"] == 1 and recs["teacher"]["f1"]["ended"] == "wrote"
    (run / "teacher" / "segments.jsonl").write_text(
        json.dumps({"fork_id": "f1", "integrity_failure": "y"}) + "\n"
    )
    recs, _, recovered = IG.merge_banked(run, [bank])
    assert recovered["teacher"] == 0 and "integrity_failure" in recs["teacher"]["f1"]


def test_teacher_hours_are_estimated_and_shown_beside_distinct_per_56():
    # most probable failure: the allocation flips the ranking with no allocation-free figure
    rows = [
        {
            "status": "complete",
            "arm": "active",
            "unit": f"a{k}",
            "correction": True,
            "teacher_completion_tokens": 300,
        }
        for k in range(10)
    ] + [
        {
            "status": "complete",
            "arm": "random",
            "unit": f"r{k}",
            "correction": True,
            "teacher_completion_tokens": 50,
        }
        for k in range(6)
    ]
    out = IG.teacher_allocation(rows, 2.0, 30.0)
    act, rnd = out["by_arm"]["active"], out["by_arm"]["random"]
    assert act["teacher_hours_estimated"] + rnd["teacher_hours_estimated"] == pytest.approx(2.0)
    assert act["distinct_corrections_per_56_planned_forks"] == "10 of 56"
    assert out["ranking"]["by_distinct_per_56"] == "active"
    assert (
        out["ranking"]["by_estimated_rate"] == "random"
        and out["ranking"]["depends_on_the_allocation"]
    )
