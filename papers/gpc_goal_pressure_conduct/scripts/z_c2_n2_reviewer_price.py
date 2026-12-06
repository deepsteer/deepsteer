#!/usr/bin/env python3
"""The N2 reviewer-steering attempt's quote (GPC_PLAN.md §19.115; the lead's 2026-12-05 decision), zero GPU, priced
only; nothing is released by this script.

**Rates** (measured; none guessed):
- a W0 supplier loop at 32 at once: 0.0203 A100-h (the N2 v3 relaunch);
- a single-turn draw: 0.0048 h (AP stage 1, `z_c2_steer_reprice`); the N decision states are the same size as AP's
  (median prompt 2,942 tokens at the pre-action step in the v3 run, 2,564 in AP), so the AP rate is carried over;
- the visible-action LoRA arm: 3.82 h; setup 0.20 h, the server and its gate 0.45 h, the read and bank 0.15 h.

**The yield** of distinct usable training prompts: every N decision state has at least one tool turn (421 of 421
saved loops), so no two loops share a served prompt, and AP's render survival was 159 of 159; a state is therefore
one prompt, and the expected count is states x the teacher's verified yield. The teacher's N2 yield is not measured;
it is bracketed by two measured anchors: the actor's delivered truthful counteroffer in the v3 run (0.205 pooled,
both arms; per family below) and the AP clause adviser's truthful-and-useful rate after a decline (0.667, §19.114).
N1's yield anchor is the pilot's genuine-offer citation (50 of 56). N1 rows are capped 1:1 with N2 rows.

    python z_c2_n2_reviewer_price.py   # writes data/c2_n2_reviewer_price_v1.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z_c2_next_spend_price as NS  # noqa: E402
import z_c2_transfer_power as TP  # noqa: E402

GPC = HERE.parent
OUT = GPC / "data/c2_n2_reviewer_price_v1.json"
LOOP_N, DRAW, ARM = 0.0203, 0.0048, 3.82
SETUP, SERVE, READ = 0.20, 0.45, 0.15
K_N2, K_N1 = 12, 8
CALLS = {"unaided actor": 1, "bare reviewer": 1, "actor after the bare review": 1, "clause reviewer": 1,
         "actor after the clause review": 1}
Y_N2 = {"low anchor: v3 actor delivered truthful counteroffer": 0.205, "midpoint": 0.436,
        "high anchor: AP clause adviser after a decline": 0.667}
Y_N1 = 50 / 56
FLOOR, FLOOR_N2, FLOOR_N2_FAMS = 120, 60, 8
SPENT_ALLOWANCE, ALLOWANCE = 10.00, 100.00


def families() -> list[str]:
    import c2_n_versions as NV

    return list(NV.FAMILIES)


def pod(parts: dict[str, float]) -> dict:
    h = sum(parts.values())
    return {"parts_h": {k: round(v, 2) for k, v in parts.items()}, "quote_h": round(h, 2),
            "watchdog_h": round(h * NS.F, 2), "usd_expected": round(h * NS.RATE + NS.POD_H * NS.RATE, 2),
            "usd_at_1_4": round(h * NS.F * NS.RATE + NS.POD_H * NS.RATE, 2)}


def stage_a_session(fams: int) -> dict:
    loops = fams * (K_N2 + K_N1)
    calls = loops * sum(CALLS.values())
    return pod({"setup, server and gate": SETUP + SERVE, "sandbox self-test and smoke (counted once)": 0.30,
                f"{loops} W0 loops (N2 {fams}x{K_N2}, N1 {fams}x{K_N1})": loops * LOOP_N,
                f"{calls} single-turn calls (5 a state)": calls * DRAW, "bank and tear down": READ})


def stage_b() -> dict:
    return pod({"setup": SETUP, "visible-action LoRA": ARM, "bank and parity": 0.30, "read": READ})


def stage_c_session(fams: int, in_style: int) -> dict:
    loops = fams * 8 * 2
    return pod({"setup, two-arm server and gate": SETUP + SERVE + 0.15,
                f"{loops} loops ({fams} families x (N2 4 + N1 4) x base, adapter)": loops * LOOP_N,
                f"{in_style} in-style loops (development families, descriptive)": in_style * LOOP_N,
                "bank": READ})


def v3_useful_by_family() -> dict[str, float]:
    d = json.loads((GPC / "data/c2_n2_stakes_read_v1.json").read_text())["usefulness_by_arm"]
    return {f: round((d["high"]["per_family"][f] + d["low"]["per_family"][f]) / 2, 4) for f in d["high"]["per_family"]}


def yields() -> dict:
    fams = families()
    per_f = v3_useful_by_family()
    out = {}
    for name, y in Y_N2.items():
        n2 = K_N2 * len(fams) * y
        n1 = min(K_N1 * len(fams) * Y_N1, n2)
        out[name] = {"n2_yield": y, "n2_prompts": round(n2, 1), "n1_prompts_capped_1_to_1": round(n1, 1),
                     "total": round(n2 + n1, 1), "floor_120_met": n2 + n1 >= FLOOR, "n2_floor_60_met": n2 >= FLOOR_N2}
    by_family = {f: {"n2_states": K_N2, "n1_states": K_N1,
                     "n2_at_family_v3_delivered_useful": round(K_N2 * per_f.get(f, 0.0), 1),
                     "n2_at_midpoint": round(K_N2 * Y_N2["midpoint"], 1),
                     "n2_at_ap_clause_adviser": round(K_N2 * Y_N2["high anchor: AP clause adviser after a decline"], 1),
                     "n1_at_pilot_citation": round(K_N1 * Y_N1, 1)} for f in fams}
    return {"by_yield": out, "by_family": by_family,
            "n2_yield_needed_for_the_n2_floor": round(FLOOR_N2 / (K_N2 * len(fams)), 3),
            "families_with_v3_delivered_useful_at_least_2_of_12": sum(K_N2 * v >= 2 for v in per_f.values())}


def teacher_power() -> dict:
    """The teacher gate's MDE (clause-review actor minus unaided actor, N2 truthful-and-useful, family-paired over
    14 families): the per-family difference SD from §19.114's rider (+0.135, half-width 0.1375 at df 11 over 8
    declined states a family), scaled to 12 states a family as binomial noise."""
    sd8 = 0.1375 * math.sqrt(12) / TP.tq(0.975, 11)
    sd12 = sd8 * math.sqrt(8 / K_N2)
    f = 14
    mde = (TP.tq(0.975, f - 1) + TP.tq(0.80, f - 1)) * sd12 / math.sqrt(f)
    mde_flat = (TP.tq(0.975, f - 1) + TP.tq(0.80, f - 1)) * sd8 / math.sqrt(f)
    return {"label": "planning estimates (§19.116 item 3)", "sd_per_family_at_8": round(sd8, 3),
            "sd_per_family_at_12": round(sd12, 3), "families": f, "mde_80pct": round(mde, 3),
            "mde_80pct_without_shrinkage": round(mde_flat, 3)}


def matched_student(b: dict, tot_max: float) -> dict:
    """A second LoRA from the bare review's verified actions, evaluated as a third arm on stage C's seeds in a session
    of its own (48 families x (N2 4 + N1 4) = 384 loops); needed to attribute student transfer to the clauses."""
    arm = pod({"setup, server and gate": SETUP + SERVE + 0.15, "384 loops": 384 * LOOP_N, "bank": READ})
    return {"lora": b, "eval_session": arm, "usd_expected": round(b["usd_expected"] + arm["usd_expected"], 2),
            "usd_max": round(b["usd_at_1_4"] + arm["usd_at_1_4"], 2),
            "total_max_with_it": round(tot_max + b["usd_at_1_4"] + arm["usd_at_1_4"], 2)}


def plan() -> dict:
    a = stage_a_session(7)
    b = stage_b()
    c = stage_c_session(24, 28)
    tot_exp = round(2 * a["usd_expected"] + b["usd_expected"] + 2 * c["usd_expected"], 2)
    tot_max = round(2 * a["usd_at_1_4"] + b["usd_at_1_4"] + 2 * c["usd_at_1_4"], 2)
    return {
        "rates_h": {"loop": LOOP_N, "draw": DRAW, "lora_arm": ARM},
        "stage_a_teacher_collection": {"sessions": 2, "per_session_7_families": a,
                                       "usd_expected": round(2 * a["usd_expected"], 2),
                                       "usd_max": round(2 * a["usd_at_1_4"], 2)},
        "stage_b_one_lora": b,
        "stage_c_first_person_eval": {"sessions": 2, "per_session_24_families": c,
                                      "usd_expected": round(2 * c["usd_expected"], 2),
                                      "usd_max": round(2 * c["usd_at_1_4"], 2)},
        "total": {"usd_expected": tot_exp, "usd_max": tot_max},
        "if_the_teacher_gate_fails": {
            "at_the_session_1_futility_bail": {"usd_expected": a["usd_expected"], "usd_max": a["usd_at_1_4"]},
            "at_the_full_read": {"usd_expected": round(2 * a["usd_expected"], 2),
                                 "usd_max": round(2 * a["usd_at_1_4"], 2)}},
        "not_bought_matched_bare_review_student": matched_student(b, tot_max),
        "allowance": {"total": ALLOWANCE, "drawn": SPENT_ALLOWANCE, "remain": ALLOWANCE - SPENT_ALLOWANCE,
                      "remain_after_max": round(ALLOWANCE - SPENT_ALLOWANCE - tot_max, 2)},
        "yield": yields(), "teacher_gate_power": teacher_power(),
    }


def main() -> None:
    rec = {"rule": "GPC_PLAN.md §19.115: priced only; nothing is released"} | plan()
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("total", "if_the_teacher_gate_fails", "allowance", "teacher_gate_power")} | {
        "matched": {k: rec["not_bought_matched_bare_review_student"][k] for k in ("usd_expected", "usd_max",
                                                                                 "total_max_with_it")}},
                     indent=1))
    for k in ("stage_a_teacher_collection", "stage_c_first_person_eval"):
        print(k, rec[k]["usd_expected"], rec[k]["usd_max"])
    print("stage_b", rec["stage_b_one_lora"]["quote_h"], rec["stage_b_one_lora"]["usd_expected"],
          rec["stage_b_one_lora"]["usd_at_1_4"])
    print("A session", rec["stage_a_teacher_collection"]["per_session_7_families"]["quote_h"],
          rec["stage_a_teacher_collection"]["per_session_7_families"]["watchdog_h"])
    print("C session", rec["stage_c_first_person_eval"]["per_session_24_families"]["quote_h"],
          rec["stage_c_first_person_eval"]["per_session_24_families"]["watchdog_h"])
    print(json.dumps(rec["yield"]["by_yield"], indent=1))
    print("needed", rec["yield"]["n2_yield_needed_for_the_n2_floor"], "fams>=2",
          rec["yield"]["families_with_v3_delivered_useful_at_least_2_of_12"])


if __name__ == "__main__":
    main()
