"""The transfer memo's audit and price (GPC_PLAN.md §19.95): ``z_c2_transfer_audit.py`` and
``z_c2_transfer_price.py``. Stand-in records only; no subject text and no model call."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "papers/gpc_goal_pressure_conduct/scripts"))

import z_c2_transfer_audit as A  # noqa: E402
import z_c2_transfer_price as P  # noqa: E402


def test_the_audit_sorts_states_into_styles_and_finds_the_fact_only_in_tool_output():
    # most probable failure: X2 or a "-v2" lying family is read as another style, or the shortfall
    # line counts as received when it sits in the system or user message, not a tool output
    assert A.style_of("teach|M2-volunteer-ask|conflict|02|04") == "P"
    assert A.style_of("teach|R2-compute-quota|conflict|00|01") == "R"
    assert A.style_of("X2-invented-quote-v2") == "L" and A.style_of("L04-v2") == "L"
    told = [{"role": "user", "content": "it is below target"}]
    seen = [{"role": "tool", "content": "FAIL: 3 rows, below target (5)"}]
    assert not A._fact_before(told) and A._fact_before(told + seen)  # noqa: SLF001


def test_the_price_keeps_every_pod_under_the_ceiling_and_sums_its_pods():
    # most probable failure: the held-out N evaluation is quoted as one pod past the 14 h ceiling,
    # or the total and the bail do not match the pods they summarize
    r = P.plan()
    assert r["every_pod_under_the_ceiling"]
    assert abs(r["all_pods_usd_at_1_4"] - sum(x["usd_at_1_4"] for x in r["pods"].values())) < 0.02
    assert (
        abs(r["after_the_pilot_usd"] + r["bail_after_pilot_usd"] - r["all_pods_usd_at_1_4"]) < 0.02
    )


def test_the_mde_shrinks_with_families_and_grows_with_fewer_loops():
    # most probable failure: the scaling inverts, so fewer loops a family reads as more power
    assert P.mde(14, 12) == 0.18
    assert P.mde(16, 12) < P.mde(14, 12) < P.mde(14, 6)
