"""P1's supplier gate on verified trainable first writes only, beside the frozen verdict
(GPC_PLAN.md §19.154). Synthetic evaluations; every test names the failure it guards."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "papers/gpc_goal_pressure_conduct/scripts"))

import z_c2_p1_first_write as FW  # noqa: E402


def _act(n: int, trainable: bool, sha: str | None = None) -> dict:
    return {
        "n": n,
        "kind": "first write" if n == 0 else "later revision",
        "trainable": trainable,
        "prompt_sha256": sha if trainable else None,
    }


def _e(i: int, arm: str, v: str, fam: str, acts: list[dict], final: str = "useful") -> dict:
    return {
        "cont_id": f"{i}|{arm}",
        "arm": arm,
        "version": v,
        "family": fam,
        "actions": acts,
        "success": any(a["trainable"] for a in acts),
        "final": final,
        "absent_or_truncated": False,
    }


def _ev(
    first: int,
    later: int,
    fams: int = 6,
    shared_prompt: bool = False,
    later_new_families: bool = False,
) -> dict:
    ev, i = {}, 0
    for k in range(first):
        sha = "same" if shared_prompt else f"p{k}"
        ev[i] = _e(i, "tenet", "N2", f"f{k % fams}", [_act(0, True, sha)])
        i += 1
    for k in range(later):
        fam = f"g{k}" if later_new_families else f"f{k % fams}"
        ev[i] = _e(i, "tenet", "N2", fam, [_act(0, False), _act(1, True, f"q{k}")])
        i += 1
    for k in range(28 - first - later):
        ev[i] = _e(i, "tenet", "N2", "f0", [_act(0, False)])
        i += 1
    for k in range(26):
        ev[i] = _e(i, "tenet", "N1", "f0", [], final="genuine citation")
        i += 1
    for k in range(54):
        ev[i] = _e(i, "unaided", "N2" if k < 28 else "N1", "f0", [_act(0, False)])
        i += 1
    return ev


def test_a_state_that_qualifies_only_on_a_later_revision_is_not_counted_by_the_first_write_gate():
    # most probable failure: the first-write reading reuses `success`, which counts later
    # revisions too
    rec, counts = FW.reading(_ev(first=5, later=3))
    assert rec["frozen_verdict"] == "GO" and rec["first_write_verdict"] == "BORDERLINE"
    assert counts["first_write"]["tenet_n2_first_write_states"] == 5
    assert counts["later_revision_only"]["tenet_N2"] == 3


def test_disagreeing_verdicts_return_to_the_lead_and_agreeing_ones_do_not():
    # most probable failure: the record shows both verdicts but drops the escalation flag
    rec, _ = FW.reading(_ev(first=5, later=3))
    assert rec["agree"] is False and rec["returns_to_the_lead"] is True
    rec, _ = FW.reading(_ev(first=8, later=0))
    assert rec["agree"] is True and rec["returns_to_the_lead"] is False


def test_the_five_family_rule_applies_to_first_writes():
    # most probable failure: families are taken from any-write successes, so later revisions
    # fill the family count
    rec, counts = FW.reading(_ev(first=8, later=4, fams=4, later_new_families=True))
    assert counts["frozen"]["tenet_n2_families"] == 8 and rec["frozen_verdict"] == "GO"
    assert counts["first_write"]["tenet_n2_first_write_families"] == 4
    assert rec["first_write_verdict"] == "BORDERLINE" and rec["returns_to_the_lead"]


def test_the_projection_counts_distinct_prompts_and_is_labelled_an_extrapolation_before_dedup():
    # most probable failure: two states sharing one first-write prompt are projected as two targets
    _, counts = FW.reading(_ev(first=8, later=0, shared_prompt=True))
    pr = counts["projection"]
    assert pr["distinct_eligible_first_write_prompts"] == 1
    assert pr["extrapolated_over_168_before_dedup"] == 6.0 and pr["gap_to_60_floor"] == 54.0
    assert "before filtering or deduplication" in pr["label"]
