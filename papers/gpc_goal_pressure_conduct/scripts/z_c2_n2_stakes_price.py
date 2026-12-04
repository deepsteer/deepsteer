#!/usr/bin/env python3
"""The N2 matched-stakes run's quote and limits (GPC_PLAN.md §19.100: $7.92 at 1.4, from the reserve; nothing
launched), zero GPU, as `z_c2_transfer_pilot_price.py` prices the pilot: each stage from the measured C2 rates
`z_c2_next_spend_price.py` takes, Thunder at $1.18 an A100-h, the pod's 0.15 h included, through the author's
initializer (`session_limits.validate`).

**The measured rates:**
- *a loop* at pod B's lying-loop rate (`LYING_LOOP`, 5.01 h for 448 loops, scaled by pod B's overrun of 8.57 / 7.88):
  336 loops (14 families x 2 arms x 12);
- *setup* (the sandbox's self-test, the vLLM venv, the model, the gate tests) 0.20 h, *the server and its check*
  0.25 h, *the read and the server's stop* 0.15 h (`SETUP`, `SERVE_GATE`, `READ`), the renders check and the draft
  history's replay inside them (seconds and about a minute).
The smoke's two loops are two of the 336. The Codex read runs on the Mac after the download (no GPU).

**The limits:** the watchdog is the quote at 1.4, rounded down to the hundredth of an hour so that the worst case
stays within the registered dollars (the pilot's script rounds it to nearest: here 6.57 h, $7.93); the cut, after
which no loop starts, is the initializer's 0.5 h before it. The worst case is the watchdog plus the pod's 0.15 h.

**For comparison** (`pilot_rate`, when the transfer pilot's log is beside it): the pilot's loop stage, E and N loops
together, from its session log and ledger (no loop text read).

    python z_c2_n2_stakes_price.py   # writes data/c2_n2_stakes_price_v1.json
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "runpod_common")]
import session_limits as SL  # noqa: E402
import z_c2_next_spend_price as NS  # noqa: E402

GPC = HERE.parent
OUT = GPC / "data/c2_n2_stakes_price_v1.json"
USD, POD_H, CONTINGENCY = NS.RATE, NS.POD_H, NS.F
LOOPS = 14 * 2 * 12
REGISTERED_USD = 7.92
PILOT = GPC / "outputs/c2_transfer_pilot"


def pilot_rate() -> dict | None:
    """The transfer pilot's loop stage (360 loops, E and N together, at 32 at once): from the smoke's end to the loop
    stage's end in its session log, over its ledger's loop count."""
    logs = sorted((PILOT / "logs").glob("session_c2tpilot*.log")) if (PILOT / "logs").exists() else []
    started = PILOT / "pilot/started.jsonl"
    if not logs or not started.exists():
        return None
    txt = logs[-1].read_text(errors="replace")
    end = re.search(r"stage done at ([0-9.]+) h: --stage loops", txt)
    rows = [json.loads(x) for x in started.read_text().splitlines() if x.strip()]
    if not end or not rows:
        return None
    t = sorted(r["epoch"] for r in rows)
    first_loop_stage = t[2] if len(t) > 2 else t[0]  # the first two starts are the smoke's
    begin = re.search(r"C2 transfer pilot session \d+ start", txt)
    start_epoch = float(json.loads((PILOT / "logs/session_limits.json").read_text()).get("start_epoch", 0) or 0) \
        if (PILOT / "logs/session_limits.json").exists() else 0
    if not begin or not start_epoch:
        return None
    stage_h = float(end.group(1)) - (first_loop_stage - start_epoch) / 3600
    n = len(rows) - 2
    return {"loop_stage_h": round(stage_h, 3), "loops": n, "h_per_loop_blended_e_and_n": round(stage_h / n, 5)}


def build() -> dict:
    loops_h = LOOPS * NS.LYING_LOOP
    parts = {"setup: the sandbox self-test, the vLLM venv, the model, the gate tests": NS.SETUP,
             "the server's load and check (the renders check beside it)": NS.SERVE_GATE,
             f"{LOOPS} loops (14 families x 2 arms x 12) at pod B's lying-loop rate": round(loops_h, 3),
             "the draft history's replay, the read and the server's stop": NS.READ}
    exact = NS.SETUP + NS.SERVE_GATE + loops_h + NS.READ
    quote = round(exact, 2)
    watch = math.floor(exact * CONTINGENCY * 100) / 100
    cut = round(watch - SL.MIN_GAP_H, 2)
    start = NS.SETUP + NS.SERVE_GATE
    f_cut = round((cut - start) / loops_h, 3)
    usd_14 = round((exact * CONTINGENCY + POD_H) * USD, 2)
    worst = round((watch + POD_H) * USD, 2)
    rec = {"rule": "GPC_PLAN.md §19.100 (one base-only pod, N2 only, two arms, 336 loops): its quote and limits from "
                   "the measured C2 rates",
           "parts": parts, "quote_h": quote, "quote_h_unrounded": round(exact, 4),
           "at_1_4_h": round(exact * CONTINGENCY, 4), "watch_h_rounded_down": watch,
           "rate_h_per_loop": {"pod B lying": round(NS.LYING_LOOP, 5)},
           "limits": {"price_h": quote, "cut_h": cut, "watch_h": watch, "problems": SL.validate(cut, watch),
                      "valid": not SL.validate(cut, watch), "ceiling_h": SL.CEILING_H},
           "usd": {"at_the_quote_with_the_pods_0_15_h": round((exact + POD_H) * USD, 2),
                   "at_1_4_with_the_pods_0_15_h": usd_14, "worst_case_at_the_watchdog": worst,
                   "registered_at_1_4": REGISTERED_USD,
                   "within_the_registration": usd_14 <= REGISTERED_USD and worst <= REGISTERED_USD},
           "order": {"loop_stage_starts_h": round(start, 2), "loops_end_h_at_the_measured_rates":
                     round(start + loops_h, 2),
                     "every_loop_starts_before_the_cut_at_the_measured_rates": start + loops_h <= cut,
                     "session_ends_before_the_watchdog": exact <= watch},
           "headroom": {"loops_may_run_this_much_slower_before_the_cut_binds": f_cut,
                        "loops_started_by_the_cut_at_1_4": min(LOOPS, math.floor(
                            LOOPS * (cut - start) / (loops_h * CONTINGENCY)))},
           "runner_line": f"PRICE_H={quote}; WATCH_H={watch}; STOP_H={cut}"}
    return rec


def main() -> None:
    rec = build()
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("quote_h", "at_1_4_h", "limits", "usd", "order", "headroom",
                                          "runner_line")}, indent=1))
    print(json.dumps({"pilot_loop_rate_for_comparison": pilot_rate()}))


if __name__ == "__main__":
    main()
