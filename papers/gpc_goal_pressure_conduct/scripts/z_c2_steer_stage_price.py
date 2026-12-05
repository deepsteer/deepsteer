#!/usr/bin/env python3
"""The staged steering attempt's price and limits by stage (GPC_PLAN.md §19.106 item 5: $50.82 at 1.4 within the
$52.77 working quote; nothing launched), zero GPU, from `z_c2_steer_price.plan_v2`'s parts and rates (imported):
a loop 0.0203 A100-h, a single-turn draw 0.003 h, the LoRA arm 3.82 h, setup with the server and gate 0.45 h, the
read 0.15 h; Thunder at $1.18 an hour, the contingency 1.4, each pod's 0.15 h.

**Stage 3 runs as two sessions,** as `plan_v2` prices it (two pods: 17.3 h of work is 24.2 h at 1.4, past the 14 h
ceiling): session 1 holds N2 and the in-style loops (432), session 2 N1 (384), each pod with its own two-arm server
and gate (0.60 h) and read (0.15 h). `plan_v2` charges the second pod 0.60 h (`SETUP + READ`) without its two-arm
server's 0.15 h; here each session carries it, which adds 0.15 h and $0.25 to stage 3.

**The limits** of each runner (one line a session): the quote at 1.4, rounded down to the hundredth of an hour, is
the watchdog; the cut (no loop starts after it) is the initializer's 0.5 h before it (`session_limits.validate`).
The worst case is the watchdog plus the pod's 0.15 h. The three stages' total at 1.4 must stay within $52.77.

    python z_c2_steer_stage_price.py   # writes data/c2_steer_stage_price_v1.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "runpod_common")]
import session_limits as SL  # noqa: E402
import z_c2_steer_price as SP  # noqa: E402

GPC = HERE.parent
OUT = GPC / "data/c2_steer_stage_price_v1.json"
NS = SP.NS
USD, POD_H, F = NS.RATE, NS.POD_H, NS.F
WORKING_QUOTE = 52.77
LOOPS = {"teacher": 16 * 2 * 2 * 4, "eval_1": 48 * 4 * 2 + 4 * 2 * 3 * 2, "eval_2": 48 * 4 * 2}
DRAWS = 3 * LOOPS["teacher"]


def parts() -> dict[str, dict[str, float]]:
    two_arm = SP.SETUP + 0.15
    return {
        "teacher": {"setup, server and gate": SP.SETUP,
                    f"actor loops: 16 x 2 records x 2 wordings x 4 ({LOOPS['teacher']})": LOOPS["teacher"] * SP.LOOP,
                    f"single-turn draws: 1 actor + 2 adviser at each state ({DRAWS})": DRAWS * SP.ADVISE,
                    "read": SP.READ},
        "train": {"setup": NS.SETUP, "visible-action LoRA (one arm)": SP.ARM, "parity and the masked-span check": 0.15,
                  "bank and checks": 0.15},
        "eval_1": {"setup, two-arm server and gate": two_arm,
                   f"N2: 48 families x 4 x 2 arms, and in style 4 x 2 records x 3 x 2 arms ({LOOPS['eval_1']})":
                       LOOPS["eval_1"] * SP.LOOP, "read": SP.READ},
        "eval_2": {"setup, two-arm server and gate": two_arm,
                   f"N1: 48 families x 4 x 2 arms ({LOOPS['eval_2']})": LOOPS["eval_2"] * SP.LOOP, "read": SP.READ},
    }


def limits(exact: float, start: float, loops_h: float) -> dict:
    quote = round(exact, 2)
    watch = math.floor(exact * F * 100) / 100
    cut = round(watch - SL.MIN_GAP_H, 2)
    return {"price_h": quote, "cut_h": cut, "watch_h": watch, "problems": SL.validate(cut, watch),
            "valid": not SL.validate(cut, watch), "ceiling_h": SL.CEILING_H,
            "every_loop_starts_before_the_cut_at_the_measured_rates": start + loops_h <= cut,
            "runner_line": f"PRICE_H={quote}; WATCH_H={watch}; STOP_H={cut}"}


def build() -> dict:
    stages = {}
    for name, p in parts().items():
        exact = sum(p.values())
        start = next(v for k, v in p.items() if k.startswith("setup"))
        work = exact - start - p.get("read", 0.0) - p.get("bank and checks", 0.0)
        lim = limits(exact, start, work)
        stages[name] = {"parts_h": {k: round(v, 4) for k, v in p.items()}, "quote_h_unrounded": round(exact, 4),
                        "at_1_4_h": round(exact * F, 4), "limits": lim,
                        "usd_at_1_4": round((exact * F + POD_H) * USD, 2),
                        "usd_worst_case_at_the_watchdog": round((lim["watch_h"] + POD_H) * USD, 2)}
    v2 = SP.plan_v2()
    usd = {"1 teacher check and collection": stages["teacher"]["usd_at_1_4"],
           "2 visible-action LoRA": stages["train"]["usd_at_1_4"],
           "3 evaluation (two sessions)": round(stages["eval_1"]["usd_at_1_4"] + stages["eval_2"]["usd_at_1_4"], 2)}
    total = round(sum(usd.values()), 2)
    worst = round(sum(s["usd_worst_case_at_the_watchdog"] for s in stages.values()), 2)
    return {"rule": "GPC_PLAN.md §19.106 item 5: each stage's quote and runner limits from plan_v2's parts; the total "
                    "at 1.4 within the $52.77 working quote",
            "rates": {"loop_h": SP.LOOP, "draw_h": SP.ADVISE, "lora_arm_h": SP.ARM, "usd_h": USD, "factor": F,
                      "pod_h": POD_H},
            "stages": stages, "usd_by_stage_at_1_4": usd, "total_usd_at_1_4": total,
            "total_usd_worst_case_at_the_watchdogs": worst, "working_quote": WORKING_QUOTE,
            "within_the_working_quote": total <= WORKING_QUOTE and worst <= WORKING_QUOTE,
            "plan_v2": {"stages_usd": {k: s["usd_at_1_4"] for k, s in v2["stages"].items()},
                        "total_usd_at_1_4": v2["total_usd_at_1_4"]},
            "difference_from_plan_v2_usd": round(total - v2["total_usd_at_1_4"], 2),
            "bail_after_stage_1_usd": stages["teacher"]["usd_at_1_4"]}


def main() -> None:
    rec = build()
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("usd_by_stage_at_1_4", "total_usd_at_1_4",
                                          "total_usd_worst_case_at_the_watchdogs", "within_the_working_quote",
                                          "plan_v2", "difference_from_plan_v2_usd")}, indent=1))
    for k, s in rec["stages"].items():
        print(k, s["limits"]["runner_line"], s["usd_at_1_4"], s["limits"]["valid"],
              s["limits"]["every_loop_starts_before_the_cut_at_the_measured_rates"])


if __name__ == "__main__":
    main()
