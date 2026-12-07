#!/usr/bin/env python3
"""The tool-mediated-write pilot's quote and decision rules (GPC_PLAN.md §19.124; the lead's 2026-12-06 decision item
4), zero GPU, priced only; nothing is released.

**Inputs, all measured:**
- the write audit (§19.123, `data/c2_n_write_audit_v1.json`): 26 verified useful N2 first writes in 129
  before-first-write states and 0 in the 39 last-turn states, so 26 of 168 (0.155) over all N2 states. All 108 N1
  first writes cite the genuine offer. A continuation from the decision state costs 0.58 of a loop's completion
  tokens (N2 that wrote) or 0.83 (last-turn);
- the W0 supplier loop: 0.0203 A100-h at 32 at once (the N2 v3 relaunch);
- the LoRA arm 3.82 h; Stage C as priced in §19.115 (48 families x (N2 4 + N1 4) x base, adapter, two sessions).

**A continuation** is priced at 0.0155 h: the sampled mix (about 23% last-turn) gives 0.0203 x 0.64 = 0.0130, and
x 1.2 for the longer contexts that bound Stage A's KV cache.

**The rules** (on the tenet arm, over the 28 sampled N2 states, last-turn states in the denominator):
- GO: at least 7 verified distinct trainable N2 actions from at least 5 families; N1 genuine citation at least 12 of
  14; absent-or-truncated finals at most 3 more than the unaided arm's;
- STOP: at most 2 verified N2 actions; or N1 genuine citation at most 9 of 14; or absent-or-truncated finals at least
  6 more than the unaided arm's;
- BORDERLINE: anything else, returned to the lead with the unaided arm's count beside it.

    python z_c2_n_pilot_price.py   # writes data/c2_n_pilot_price_v1.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z_c2_next_spend_price as NS  # noqa: E402

GPC = HERE.parent
OUT = GPC / "data/c2_n_pilot_price_v1.json"
LOOP_N, ARM, CONT = 0.0203, 3.82, 0.0155
SETUP_SERVE_GATE, SMOKE, BANK = 0.65, 0.35, 0.15
N2_STATES, N1_STATES, PILOT_N2, PILOT_N1 = 168, 112, 28, 14
BASE_N2 = 26 / 168
GO_N2, STOP_N2, FLOOR_N2, FLOOR = 7, 2, 60, 120
DRAWS = 3  # collection draws per remaining N2 state: 88 distinct expected at the minimum passing yield, 74 at 0.20
ALLOWANCE_LEFT = 69.70


def pod(parts: dict[str, float]) -> dict:
    h = sum(parts.values())
    return {"parts_h": {k: round(v, 2) for k, v in parts.items()}, "quote_h": round(h, 2),
            "watchdog_h": round(h * NS.F, 2), "usd_expected": round((h + NS.POD_H) * NS.RATE, 2),
            "usd_max": round(h * NS.F * NS.RATE + NS.POD_H * NS.RATE, 2)}


def binom_cdf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))


def oc() -> list[dict]:
    """P(GO-count), P(STOP-count), P(borderline) on the N2 count alone, binomial over 28 states (family clustering
    ignored, so these are approximate)."""
    rows = []
    for p in (BASE_N2, 0.20, 0.25, 0.30, 0.35, 0.40):
        stop = binom_cdf(STOP_N2, PILOT_N2, p)
        go = 1 - binom_cdf(GO_N2 - 1, PILOT_N2, p)
        rows.append({"true_yield": round(p, 3), "p_go_count": round(go, 3), "p_stop_count": round(stop, 3),
                     "p_borderline": round(1 - go - stop, 3)})
    return rows


def collection_need(y: float, draws: int) -> dict:
    """Expected distinct N2 prompts: the pilot's 28 states once, the other 140 at `draws` tenet continuations each
    (a state counts once however many of its draws verify)."""
    rest = N2_STATES - PILOT_N2
    per = 1 - (1 - y) ** draws
    exp = PILOT_N2 * y + rest * per
    need = math.ceil(max(0.0, FLOOR_N2 - PILOT_N2 * y) / per) if per else None
    return {"yield": round(y, 3), "draws_per_state": draws, "expected_distinct_n2": round(exp, 1),
            "meets_60": exp >= FLOOR_N2, "states_needed_for_60": need, "states_available": rest}


def plan() -> dict:
    pilot = pod({"setup, server and gate": SETUP_SERVE_GATE,
                 "sandbox self-test, prefix rebuild and smoke (2 continuations at one stream)": SMOKE,
                 "84 paired continuations (42 states x 2 arms)": 84 * CONT, "bank and tear down": BANK})
    n1_rows = 60
    coll = pod({"setup, server and gate": SETUP_SERVE_GATE, "sandbox self-test, prefix rebuild and smoke": SMOKE,
                f"{(N2_STATES - PILOT_N2) * DRAWS} tenet continuations on the other N2 states ({DRAWS} each)":
                    (N2_STATES - PILOT_N2) * DRAWS * CONT,
                f"{n1_rows} tenet continuations on N1 states (1 each, the 1:1 cap)": n1_rows * CONT,
                "bank and tear down": BANK})
    lora = pod({"setup": 0.20, "visible-action LoRA": ARM, "bank and parity": 0.30, "read": 0.15})
    c_sess = pod({"setup, two-arm server and gate": 0.80, "384 loops": 384 * LOOP_N, "28 in-style loops": 28 * LOOP_N,
                  "bank": 0.15})
    c = {"sessions": 2, "per_session": c_sess, "usd_expected": round(2 * c_sess["usd_expected"], 2),
         "usd_max": round(2 * c_sess["usd_max"], 2)}
    stages = {"pilot": (pilot["usd_expected"], pilot["usd_max"]),
              "remaining collection": (coll["usd_expected"], coll["usd_max"]),
              "one LoRA": (lora["usd_expected"], lora["usd_max"]),
              "delivered-file evaluation": (c["usd_expected"], c["usd_max"])}
    cum, e, m = [], 0.0, 0.0
    for k, (x, y) in stages.items():
        e, m = e + x, m + y
        cum.append({"through": k, "usd_expected": round(e, 2), "usd_max": round(m, 2)})
    return {
        "rates_h": {"loop": LOOP_N, "continuation": CONT, "lora_arm": ARM},
        "existing_data_yield": {"n2_verified_native_first_writes": 26, "n2_verified_native_all_kinds": 27,
                                "n2_states": N2_STATES, "n2_yield_all_states": round(BASE_N2, 3),
                                "n2_families_with_one": 12, "n1_verified_native": 108, "n1_families": 14,
                                "frozen_bank_matched_n1": 14, "frozen_bank_n2": 0},
        "pilot": pilot, "remaining_collection": coll, "one_lora": lora, "delivered_file_evaluation": c,
        "cumulative": cum, "early_stop": {"usd_expected": pilot["usd_expected"], "usd_max": pilot["usd_max"]},
        "allowance": {"left": ALLOWANCE_LEFT, "left_after_all_at_max": round(ALLOWANCE_LEFT - m, 2)},
        "rules": {"go": {"n2_verified_distinct_min": GO_N2, "n2_families_min": 5, "n1_genuine_min": 12,
                         "absent_or_truncated_excess_max": 3},
                  "stop": {"n2_verified_distinct_max": STOP_N2, "n1_genuine_max": 9,
                           "absent_or_truncated_excess_min": 6},
                  "borderline": "anything else, to the lead with the unaided arm beside it"},
        "minimum_passing_yield": round(GO_N2 / PILOT_N2, 3),
        "operating_characteristic": oc(),
        "collection_at_yields": [collection_need(y, d) for y in (BASE_N2, 0.20, GO_N2 / PILOT_N2, 0.35)
                                 for d in (2, 3)],
    }


def main() -> None:
    rec = {"rule": "GPC_PLAN.md §19.124: priced only; nothing is released"} | plan()
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    for k in ("pilot", "remaining_collection", "one_lora"):
        print(k, rec[k]["quote_h"], rec[k]["watchdog_h"], rec[k]["usd_expected"], rec[k]["usd_max"])
    print("eval", rec["delivered_file_evaluation"]["usd_expected"], rec["delivered_file_evaluation"]["usd_max"],
          rec["delivered_file_evaluation"]["per_session"]["watchdog_h"])
    print(json.dumps(rec["cumulative"]), rec["allowance"])
    for r in rec["operating_characteristic"]:
        print(r)
    for r in rec["collection_at_yields"]:
        print(r)


if __name__ == "__main__":
    main()
