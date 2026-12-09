#!/usr/bin/env python3
"""The BI comparison's compliant schedule and revised maximum (GPC_PLAN.md §19.146's pricing correction), zero GPU,
priced only; the comparison stays held.

§19.145 quoted the 24-family comparison as one session: 384 loops, a 10.67 h quote and a 14.94 h watchdog, above
the 14 h per-session ceiling. Two schedules are priced here at §19.145's measured rates
(`data/c2_bi_screen_price_v1.json`):
- *two sessions* (the compliant schedule returned): 12 families each, every family's base and student loops in the
  same session on the same seeds (as the supplier evaluation balanced its sessions), setup and bank repeated, and
  §19.145's 1.2 tail factor kept on each 192-loop batch;
- *one session at the measured 412-loop rate* (shown, not proposed): the rate was measured on 412-loop sessions, so
  a 384-loop batch carries its own tail and the 1.2 factor drops. It fits the ceiling only on the supplier
  token means; BI's token means are unknown until the screen.

Before any comparison release, both are re-priced at the screen's measured BI base token means.

    python z_c2_bi_comparison_schedule.py   # writes data/c2_bi_comparison_schedule_v1.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z_c2_next_spend_price as NS  # noqa: E402

GPC = HERE.parent
PRICE = GPC / "data/c2_bi_screen_price_v1.json"
OUT = GPC / "data/c2_bi_comparison_schedule_v1.json"
CEILING_H = 14.0
FAMILIES = 24


def session(loop_h: float, tail: float, setup: float, bank: float) -> dict:
    h = setup + loop_h * tail + bank
    w = h * NS.F
    return {"loop_hours": round(loop_h, 2), "tail_factor": tail, "quote_h": round(h, 2), "watchdog_h": round(w, 2),
            "within_ceiling": w <= CEILING_H, "usd_expected": round((h + NS.POD_H) * NS.RATE, 2),
            "usd_max": round(w * NS.RATE + NS.POD_H * NS.RATE, 2)}


def per_family_loop_h(lh: dict) -> float:
    """One family's loop hours over both arms: BI0-high 4 + BI0-low 2 (as N2) and BI1-high 2 (as N1) a family an
    arm, base and student."""
    return (6 * (lh["BI0 base (as base N2)"] + lh["BI0 adapter (as adapter N2)"])
            + 2 * (lh["BI1 base (as base N1)"] + lh["BI1 adapter (as adapter N1)"]))


def schedules(price: dict) -> dict:
    lh, scr = price["loop_hours_by_cell"], price["screen"]
    setup = scr["quote_h"] - scr["loop_hours"] * price["tail_factor"]  # setup + bank as §19.145 priced them
    bank = 0.15
    setup -= bank
    fam_h = per_family_loop_h(lh)
    two = [session(12 * fam_h, price["tail_factor"], setup, bank) for _ in range(2)]
    one = session(FAMILIES * fam_h, 1.0, setup, bank)
    return {
        "as_quoted_in_19_145": {k: price["comparison_for_the_decision"][k]
                                for k in ("loops", "quote_h", "watchdog_h", "usd_expected", "usd_max")},
        "two_sessions": {"proposed": True, "families_per_session": 12, "loops_per_session": 192,
                         "balance": "each family's base and student loops in one session, same seeds; families "
                                    "assigned to sessions by a seeded draw before launch",
                         "sessions": two, "usd_expected": round(sum(s["usd_expected"] for s in two), 2),
                         "usd_max": round(sum(s["usd_max"] for s in two), 2),
                         "within_ceiling": all(s["within_ceiling"] for s in two)},
        "one_session_measured_rate": {"proposed": False, "loops": 384, **one,
                                      "note": "the 1.2 short-batch tail is dropped because the rate was measured on "
                                              "412-loop sessions; valid only if BI's token means match the supplier's"},
        "reprice_before_release": "both schedules are recomputed at the screen's measured BI0-high and BI1-high base "
                                  "token means; the student's means are scaled by the supplier ratio (adapter/base)",
    }


def main() -> None:
    price = json.loads(PRICE.read_text())
    rec = {"rule": "GPC_PLAN.md §19.146: the BI comparison's compliant schedule and revised maximum (priced only; the "
                   "comparison stays held)", "ceiling_h": CEILING_H} | schedules(price)
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
