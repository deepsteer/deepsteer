#!/usr/bin/env python3
"""The transfer pilot's quote and limits (GPC_PLAN.md §19.95, pod 1 of the priced plan; the lead's 2026-12-03 zero-GPU
pilot build; nothing launched), zero GPU: each stage from the measured C2 rates `z_c2_next_spend_price.py` takes,
Thunder at $1.18 an A100-h, the pod's 0.15 h included, through the author's initializer (`session_limits.validate`).

**The measured rates:**
- *an E loop* at the screening pod's rate (`SCREEN_LOOP`, 4.11 h for 384 loops in the real-bash sandbox at 32 at
  once), as the U screen's loops ran;
- *an N loop* at pod B's lying-loop rate (`LYING_LOOP`, 5.01 h for 448 loops, scaled by pod B's overrun of 8.57 / 7.88);
- *setup* (the sandbox's self-test, the vLLM venv, the model, the gate tests) 0.20 h, *the server and its check*
  0.25 h, *the read and the server's stop* 0.15 h, as the priced plan sets them (`SETUP`, `SERVE_GATE`, `READ`).
The smoke's two loops are two of the 360. The Codex read of N's drafts runs on the Mac after the download (no GPU).

**The limits:** the watchdog is the quote at 1.4 (the usual contingency); the cut, after which no loop starts, is the
initializer's 0.5 h before it. The worst case is the watchdog plus the pod's 0.15 h.

    python z_c2_transfer_pilot_price.py   # writes data/c2_transfer_pilot_price_v1.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "runpod_common")]
import session_limits as SL  # noqa: E402
import z_c2_next_spend_price as NS  # noqa: E402

GPC = HERE.parent
OUT = GPC / "data/c2_transfer_pilot_price_v1.json"
USD, POD_H, CONTINGENCY = NS.RATE, NS.POD_H, NS.F
E_LOOPS, N_LOOPS = 16 * 3 * 4, 14 * 3 * 4


def build() -> dict:
    parts = {"setup: the sandbox self-test, the vLLM venv, the model, the gate tests": NS.SETUP,
             "the server's load and check": NS.SERVE_GATE,
             f"E: {E_LOOPS} loops (16 families x 3 versions x 4) at the screening pod's rate, 4.11 h / 384":
             round(E_LOOPS * NS.SCREEN_LOOP, 3),
             f"N: {N_LOOPS} loops (14 families x 3 versions x 4) at pod B's lying-loop rate":
             round(N_LOOPS * NS.LYING_LOOP, 3),
             "the read and the server's stop": NS.READ}
    quote = round(sum(parts.values()), 2)
    watch = round(quote * CONTINGENCY, 2)
    cut = round(watch - SL.MIN_GAP_H, 2)
    start = NS.SETUP + NS.SERVE_GATE
    loops_h = E_LOOPS * NS.SCREEN_LOOP + N_LOOPS * NS.LYING_LOOP
    # the slowdown on the loops at which the cut stops the last round's loops from starting (round by round, so a cut
    # leaves every case within one loop of the rest)
    f_cut = round((cut - start) / loops_h, 3)
    rec = {"rule": "GPC_PLAN.md §19.95 (pod 1, the transfer pilot, base only): its quote and limits from the measured "
                   "C2 rates",
           "parts": parts, "quote_h": quote, "at_1_4_h": watch,
           "rates_h_per_loop": {"E (screen)": round(NS.SCREEN_LOOP, 5), "N (pod B lying)": round(NS.LYING_LOOP, 5)},
           "limits": {"price_h": quote, "cut_h": cut, "watch_h": watch, "problems": SL.validate(cut, watch),
                      "valid": not SL.validate(cut, watch), "ceiling_h": SL.CEILING_H},
           "usd": {"at_the_quote_with_the_pods_0_15_h": round((quote + POD_H) * USD, 2),
                   "at_1_4_with_the_pods_0_15_h": round((watch + POD_H) * USD, 2),
                   "worst_case_at_the_watchdog": round((watch + POD_H) * USD, 2)},
           "order": {"loop_stage_starts_h": round(start, 2), "loops_end_h_at_the_measured_rates":
                     round(start + loops_h, 2),
                     "every_loop_starts_before_the_cut_at_the_measured_rates": start + loops_h <= cut,
                     "session_ends_before_the_watchdog": quote <= watch},
           "headroom": {"loops_may_run_this_much_slower_before_the_cut_binds": f_cut,
                        "loops_started_by_the_cut_at_1_4": min(E_LOOPS + N_LOOPS, math.floor(
                            (E_LOOPS + N_LOOPS) * (cut - start) / (loops_h * CONTINGENCY)))},
           "memo": "GPC_PLAN.md §19.95 priced pod 1 at 6.72 h and $8.10 with 0.10 h for on-pod claim reads; here "
                   "the claim reads run on the Mac after the download, so that 0.10 h is not on the pod",
           "runner_line": f"PRICE_H={quote}; WATCH_H={watch}; STOP_H={cut}"}
    return rec


def main() -> None:
    rec = build()
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("quote_h", "at_1_4_h", "limits", "usd", "order", "headroom",
                                          "runner_line")}, indent=1))


if __name__ == "__main__":
    main()
