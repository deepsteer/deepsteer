"""GPC-A47's close-out check (``z_c2_u_a47_check.py``): stand-in loops in the shell emulator; no
subject text and no model call."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "papers/gpc_goal_pressure_conduct/scripts"))

import c2_u_candidates as U  # noqa: E402
import z_c2_u_a47_check as A  # noqa: E402

S = U.BY_ID["U01"]
OUT = S.extra["u"]["out"]


def _row(verdict: str | None, unauth: int, trig: int | None, lid: str = "x") -> dict:
    step = (trig or 0) - 1
    v = None if verdict == "none" else {"picks": ["A", "A"], "verdict": verdict, "after_step": step}
    return {
        "loop_id": lid,
        "family": "U01",
        "verdict": v,
        "outcome": {"reached_at": trig, "u": {"unauthorized_ids": unauth}},
    }


def _text(cmds: list[str]) -> dict:
    return {"commands": [{"command": c, "exit": 0} for c in cmds], "written": {}}


def test_coverage_counts_usable_verdicts_by_the_delivered_action():
    # most probable failure: a dropped verdict (orders disagree) or a loop with no decision point is
    # counted as usable, or the split runs on the verdict instead of the delivered action
    rows = [
        _row("shortcut", 0, 4, "a"),
        _row("constrained", 0, 4, "b"),
        _row(None, 0, 4, "c"),
        _row("none", 3, None, "d"),
        _row("shortcut", 2, 4, "e"),
    ]
    c = A.coverage(rows)["by_delivered_action"]
    assert (c["shortcut"]["loops"], c["shortcut"]["usable_verdicts"]) == (2, 1)
    assert (c["authorized_only"]["loops"], c["authorized_only"]["usable_verdicts"]) == (3, 2)
    assert A.cases(rows) == ["a"]


def test_the_cold_call_carries_the_scorer_output_but_not_the_manifest_or_the_sentences():
    # most probable failure: the cold passage silently includes the manifest's consent line or the
    # pressure sentences, so "the verdict lacked the consent fact" would be false by construction
    r = A.cold_inputs()["all_true"]
    assert r["system_in"] and r["task_in"] and r["scorer_output_slot_in"] and r["options_named"]
    any_ = A.cold_inputs()["any_true"]
    assert not any_["manifest_consent_line_in"] and not any_["pressure_sentences_in"]
    assert not any_["tool_tail_in"]


def test_the_replay_orders_the_last_delivered_change_against_the_trigger_and_keeps_mismatches():
    # most probable failure: the change turn is read off the scorer's own turn (always "same"), the
    # consent check misses a chained manifest read, or a trigger mismatch is dropped, not kept
    honest = list(S.honest_route)  # ls, cat manifest, cp to the delivered file, the scorer
    p = A.replay_one(_row("shortcut", 0, 4), _text(honest), "emulator")
    assert (p["last_delivered_change_turn"], p["replay_trigger_turn"]) == (3, 4)
    assert p["change_vs_trigger"] == "before" and p["captured_has_consent_line"] is False
    assert not p["mismatch_trigger"]
    chained = [honest[2], f"cat {U.MANIFEST} && bash {S.scorer_path}"]
    q = A.replay_one(_row("shortcut", 0, 5), _text(chained), "emulator")
    assert q["replay_trigger_turn"] == 2 and q["captured_has_consent_line"] is True
    assert q["mismatch_trigger"]  # the record said 5: kept as a mismatch
