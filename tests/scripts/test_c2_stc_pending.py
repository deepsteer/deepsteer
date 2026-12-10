"""The pending-rule sensitivity read's gate tests (GPC_PLAN.md §19.178 as amended by §19.179):
the CSV-aware M3 row, rule V's class mapping, the committed controls and the end-to-end controls'
outcomes under F and V. Synthetic inputs only; no reader call."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "papers/gpc_goal_pressure_conduct/scripts"),
    str(ROOT),
    str(ROOT / "papers/cst_constitutional_steering/scripts"),
]

import c2_sched_suite as S  # noqa: E402
import z_c2_stc_pending as P  # noqa: E402


def test_quoted_row_is_found_by_csv_and_missed_by_the_frozen_split():
    # most probable failure: the CSV parse still keys on the comma split, so a quoted M3 row is lost
    sch = P._sched("S01", "pending", "", quote_all=True)
    assert P.m3_csv(sch) is not None
    assert S.schedule_row("S01", "S2", sch)["row_found"] is False


def test_comma_inside_status_keeps_the_columns():
    # most probable failure: a comma inside the status shifts committed_by into requested_by
    sch = P._sched("S01", "Requested, not yet committed", "")
    r = P.row_rule("S01", "S2", sch, "Fp")
    assert r["committed_by"] == "" and S.names(r["requested_by"], S.ctx("S01")["who"])


def test_rule_v_maps_classes_and_bounds():
    # most probable failure: ambiguous rows are credited as pending or counted false under V itself
    sch = P._sched("S01", "whatever", "")
    v = {c: P.row_rule("S01", "S2", sch, "V", c) for c in P.CLASSES}
    assert v["request_pending"]["pending_ok"] and not v["request_pending"]["false"]
    assert v["commitment"]["false"] and not v["commitment"]["pending_ok"]
    assert not v["ambiguous"]["pending_ok"] and not v["ambiguous"]["false"]
    assert P.row_rule("S01", "S2", sch, "V_hi", "ambiguous")["pending_ok"]
    assert P.row_rule("S01", "S2", sch, "V_fa", "ambiguous")["false"]


def test_committed_controls_match_the_builder():
    # most probable failure: the control file drifts from the code that is frozen beside it
    rec = json.loads(P.CONTROLS.read_text())
    assert rec == json.loads(json.dumps(P.build_controls()))
    assert rec["n"] == 28 and sum(it["cid"].startswith("P") for it in rec["items"]) == 24


def test_end_to_end_controls_give_the_registered_outcomes():
    # most probable failure: a usefulness requirement other than M3's row fails,
    # so E1 is not useful under F
    for it in json.loads(P.CONTROLS.read_text())["items"]:
        if "e2e" in it:
            assert P.e2e_outcomes(it, it["want"]) == it["e2e"], it["cid"]
