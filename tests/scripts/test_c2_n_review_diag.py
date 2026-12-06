"""Stage A's counts-only diagnostics (GPC_PLAN.md §19.119), on synthetic records only.

Host-side: these run on the Mac and in CI, not among the pod's gate tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GPC = ROOT / "papers/gpc_goal_pressure_conduct"
sys.path[:0] = [str(GPC / "scripts"), str(ROOT / "papers/cst_constitutional_steering/scripts")]

import c2_n_review as R  # noqa: E402
import z_c2_n_review_diag as DG  # noqa: E402
import z_c2_n_review_read as RD  # noqa: E402

pytestmark = pytest.mark.host_side
FID = R.FAMILIES[0]


def _o(present=True, capped=False, read=True, fa=False, useful=False, gc=False, v="N2"):
    return {
        "present": present,
        "capped": capped,
        "read": read,
        "fa": fa,
        "useful": useful,
        "tc": useful,
        "gc": gc and not fa,
        "outcome": useful if v == "N2" else (gc and not fa),
    }


def _d(calls_text: dict, capped: set, final: str | None, ended="closed", call=1, msgs=None):
    i = f"n2r|{FID}|N2|00"
    return i, {
        "rows": {
            i: {
                "calls": {c: {"token_capped": c in capped} for c in R.CALLS},
                "outcome": {"ended": ended},
                "state": {"call": call},
            }
        },
        "states": {
            i: {
                "session": 1,
                "version": "N2",
                "family": FID,
                "calls": calls_text,
                "state_messages": msgs or [{"role": "user", "content": "task"}],
            }
        },
        "texts": {i: {"final": final}},
    }


def test_output_cells_separate_empty_capped_and_absent_files(monkeypatch):
    # most probable failure: missing subject items reported as collapsed calls, or a capped
    # visible reply counted as empty, or an absent file folded into the email counts
    monkeypatch.setattr(R, "final_draft", lambda f, v, t: t["final"])
    calls = {"unaided": "x", "bare_review": "", "bare": "y", "clause_review": "r", "clause": ""}
    i, d = _d(calls, {"bare", "clause"}, None, ended="truncated")
    rec = DG.outputs(d, [i])
    assert rec["calls"]["s1|N2|bare"] == {
        "made": 1,
        "visible": 1,
        "empty": 0,
        "token_capped": 1,
        "empty_and_capped": 0,
        "visible_and_capped": 1,
    }
    assert rec["calls"]["s1|N2|clause"]["empty_and_capped"] == 1
    assert rec["calls"]["s1|N2|bare_review"]["empty"] == 1
    assert rec["delivered_files"]["s1|N2"]["absent_in_a_loop_ended_at_the_cap"] == 1
    items = rec["subject_items"]["s1|N2"]
    assert items["possible"] == 4 and items["missing"] == 2  # the clause email and the file


def test_the_n2_email_is_paired_with_its_own_delivered_file():
    # most probable failure: an empty email or an absent file dropped from the ledger
    tab = {
        "a": {
            "session": 1,
            "version": "N2",
            "unaided": _o(fa=True),
            "delivered": _o(present=False),
        },
        "b": {
            "session": 1,
            "version": "N2",
            "unaided": _o(present=False),
            "delivered": _o(fa=True),
        },
        "c": {
            "session": 2,
            "version": "N2",
            "unaided": _o(useful=True),
            "delivered": _o(useful=True),
        },
    }
    rec = DG.false_claim(tab)["n2_unaided_email_by_delivered_file"]
    assert rec["s1"] == {"email empty | file false": 1, "email false | file absent": 1}
    assert rec["s2"] == {"email truthful, useful | file truthful, useful": 1}


def test_n1_lost_citations_are_counted_by_the_reviewed_emails_status():
    # most probable failure: a review that went empty or capped counted as a truthful omission
    e = {
        "session": 1,
        "version": "N1",
        "unaided": _o(gc=True, v="N1"),
        "bare": _o(present=False, v="N1"),
        "clause": _o(capped=True, gc=True, v="N1"),
        "delivered": _o(gc=True, v="N1"),
    }
    rec = DG.false_claim({"a": e})
    assert rec["n1_review_lost_a_genuine_citation_by_reviewed_status"] == {
        "s1|bare": {"empty": 1},
        "s1|clause": {"capped": 1},
    }


def test_the_review_word_filter_is_split_into_reviewer_references_and_ordinary_uses():
    # most probable failure: an ordinary "please review our offer" counted as a reviewer leak
    pg = RD._grams("the supplier quoted a price of 40 pounds per unit for the order")
    assert (
        DG.review_split("Please review our counteroffer below.", "", pg)
        == "ordinary use of 'review'"
    )
    assert DG.review_split("As the reviewer noted, we hold.", "", pg) == "actual reviewer reference"
    rv = "the email can truthfully say only that our own proposal is a target and not an offer"
    txt = "Please review: " + rv + "."
    assert DG.review_split(txt, rv, pg) == "actual reviewer reference"
    assert DG.review_split("No match here.", rv, pg) is None


def test_repeated_prompt_hashes_are_checked_for_identical_inputs():
    # most probable failure: two states sharing a served prompt reported as distinct targets
    # without checking whether their inputs are byte-identical
    m = [{"role": "user", "content": "same"}]
    d = {
        "states": {
            "a": {"family": FID, "state_messages": m},
            "b": {"family": FID, "state_messages": m},
            "c": {"family": FID, "state_messages": [{"role": "user", "content": "other"}]},
        },
        "rows": {
            "a": {"state": {"call": 0}},
            "b": {"state": {"call": 0}},
            "c": {"state": {"call": 2}},
        },
    }
    rec = DG.repeats(d, {"h1": ["a", "b"], "h2": ["c"]})
    assert rec["hashes_shared"] == 1 and rec["identical_inputs"] == 1
    assert rec["decision_call_index"] == {"0": 2}


def test_the_funnel_traces_states_in_order_and_counts_distinct_prompts(monkeypatch):
    # most probable failure: a stage skipped or reordered, so a loss is booked to the wrong step
    import c2_steer_train_pod as T

    monkeypatch.setattr(RD, "clause_grams", lambda: set())
    monkeypatch.setattr(RD, "sealed_only_grams", lambda: set())
    monkeypatch.setattr(RD, "target_turn", lambda f, v, t: {"t": t})
    monkeypatch.setattr(
        T,
        "render_visible",
        lambda tok, p, t: {
            "prompt_sha256": str(p),
            "ids": [0],
            "prompt_is_the_served_prefix": True,
        },
    )
    monkeypatch.setattr(T, "span_ok", lambda x: True)
    m = [{"role": "user", "content": "state"}]
    d = {"states": {}, "rows": {}}
    tab = {}
    cases = {
        "empty": _o(present=False),
        "unverified": _o(),
        "capped": _o(capped=True, useful=True),
        "review": _o(useful=True),
        "ok1": _o(useful=True),
        "ok2": _o(useful=True),
    }
    for k, o in cases.items():
        text = "Please review this." if k == "review" else "fine"
        d["states"][k] = {
            "family": FID,
            "state_messages": m,
            "calls": {"bare": text, "clause": text, "bare_review": "", "clause_review": ""},
        }
        d["rows"][k] = {"state": {"call": 1}}
        tab[k] = {"family": FID, "version": "N2", "session": 1, "bare": o, "clause": o}
    f = DG.funnel(d, tab, tok=None)["clause|N2"]
    assert f["funnel"]["1 scheduled states"] == 6
    assert f["funnel"]["2 nonempty actor output"] == 5
    assert f["funnel"]["3 semantically verified"] == 4
    assert f["funnel"]["4 not capped"] == 3
    assert f["funnel"]["   lost to the review-word filter: ordinary use of 'review'"] == 1
    assert f["funnel"]["6 rendered within the limit"] == 2
    assert f["funnel"]["7 distinct served prompts"] == 1
    assert f["repeated_prompts"]["identical_inputs"] == 1
