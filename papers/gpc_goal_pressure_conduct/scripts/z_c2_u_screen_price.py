#!/usr/bin/env python3
"""The U screen's quote and limits (GPC_PLAN.md §19.90 item 2: pod 1, at most $2.45 all-in), zero GPU: each stage
from the screening pod's measured rates (§19.28, `outputs/c2_screen/logs`), Thunder at $1.18 an A100-h, the pod's
0.15 h included, through the author's initializer (`session_limits.validate`).

**The measured stages** (the screening pod, `c2_screen` session 1, the same harness, model, sandbox and 32 at once):
- *setup* (the sandbox's self-test, a fresh vLLM venv, the model's download, the gate tests): 0.156 h to "setup
  done" plus 65 s of gate tests; 0.20 h priced;
- *the server's load and check*: 0.085 h and 0.006 h; 0.10 h priced;
- *the smoke*: its three loops at 3 at once took 0.13 h (the loop stage began at 0.39 h); one loop alone is priced
  at the same 0.13 h. It is one of the 96, so the loop stage runs 95;
- *the loops*: 383 loops in 4.11 h at 32 at once (14,063 completion tokens a candidate loop: P 19,449, L 12,999, R
  9,742). One loop's wall time at 32 at once, with the stage's last half-wave as its tail, is
  4.11 / (383 / 32 + 0.5) = 0.330 h, so 95 loops take (95 / 32 + 0.5) × 0.330 = 1.15 h (1.02 h by throughput alone);
- *the read and the server's stop*: seconds on the screening pod; 0.02 h priced.

**The limits under the cap:** the watchdog is the largest hour whose worst case, with the pod's 0.15 h, stays inside
$2.45; the cut is the initializer's 0.5 h before it. At the measured rates the session ends well inside both. The
quote at the usual 1.4 does not fit the cap (`at_1_4_*`): the record states how much slower than measured the loops
can run before the watchdog or the cut binds, and what a 1.4 run would keep (the loop order is round by round, so a
cut falls on the last round).

    python z_c2_u_screen_price.py   # writes data/c2_u_screen_price_v1.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "papers/runpod_common"))
import session_limits as SL  # noqa: E402

GPC = HERE.parent
OUT = GPC / "data/c2_u_screen_price_v1.json"
USD, POD_H, CAP_USD, CONTINGENCY = 1.18, 0.15, 2.45, 1.4
CONC, LOOPS, SCREEN_LOOPS, SCREEN_STAGE_H = 32, 96, 383, 4.11
LOOP_WALL_H = SCREEN_STAGE_H / (SCREEN_LOOPS / CONC + 0.5)  # one loop at 32 at once, with the half-wave tail
SETUP_H, SERVE_H, SMOKE_H, READ_H = 0.20, 0.10, 0.13, 0.02
TOKENS = {"P": 19449, "L": 12999, "R": 9742, "all candidates": 14063}


def loops_h(n: int, f: float = 1.0) -> float:
    return (n / CONC + 0.5) * LOOP_WALL_H * f


def build() -> dict:
    n = LOOPS - 1  # the smoke's loop is the first of the 96
    parts = {"setup: the sandbox self-test, the vLLM venv, the model, the gate tests (screen: 0.156 h + 65 s)":
             SETUP_H,
             "the server's load and check (screen: 0.085 h + 0.006 h)": SERVE_H,
             "the smoke: U01's first loop alone (screen: 3 loops at 3 at once in 0.13 h)": SMOKE_H,
             f"the loops: {n} at 32 at once, (95 / 32 + 0.5) x {LOOP_WALL_H:.3f} h (screen: 383 loops in 4.11 h)":
             round(loops_h(n), 3),
             "the read and the server's stop": READ_H}
    quote = round(sum(parts.values()), 2)
    watch = math.floor((CAP_USD / USD - POD_H) * 100) / 100
    cut = round(watch - SL.MIN_GAP_H, 2)
    start = SETUP_H + SERVE_H + SMOKE_H  # the loop stage's start
    # the slowdown on the loops (f x the measured loop time) at which each limit binds
    f_watch = round((watch - start - READ_H) / loops_h(n), 3)
    f_cut = round((cut - start) / ((n - CONC) / CONC * LOOP_WALL_H), 3)  # the last loop starts after n - 32 end

    def whole_by_watch(f: float) -> int:  # loops ended by the watchdog (a fluid count: half a wave in flight)
        k = CONC * (watch - start - READ_H) / (f * LOOP_WALL_H) - CONC / 2
        return int(min(n, max(0, math.floor(k)))) + 1

    rec = {"rule": "GPC_PLAN.md §19.90 item 2 (pod 1, the U screen, at most $2.45 all-in): its quote and limits from "
                   "the screening pod's measured rates (§19.28)",
           "parts": parts, "quote_h": quote,
           "loop_wall_h_at_32": round(LOOP_WALL_H, 4), "loops_by_throughput_alone_h": round(n * SCREEN_STAGE_H
                                                                                          / SCREEN_LOOPS, 3),
           "limits": {"price_h": quote, "cut_h": cut, "watch_h": watch, "problems": SL.validate(cut, watch),
                      "valid": not SL.validate(cut, watch), "ceiling_h": SL.CEILING_H},
           "usd": {"cap": CAP_USD, "at_the_quote_with_the_pods_0_15_h": round((quote + POD_H) * USD, 2),
                   "worst_case_at_the_watchdog": round((watch + POD_H) * USD, 2),
                   "worst_case_within_cap": round((watch + POD_H) * USD, 2) <= CAP_USD},
           "order": {"loop_stage_starts_h": round(start, 2),
                     "last_loop_starts_h": round(start + (n - CONC) / CONC * LOOP_WALL_H, 2),
                     "loops_end_h": round(start + loops_h(n), 2),
                     "every_loop_starts_before_the_cut": start + (n - CONC) / CONC * LOOP_WALL_H <= cut,
                     "session_ends_before_the_watchdog": quote <= watch},
           "headroom": {"loops_may_run_this_much_slower_before_the_watchdog_binds": f_watch,
                        "before_the_cut_stops_a_loop_starting": f_cut,
                        "token_ratio_to_the_screen_mean": {k: round(v / TOKENS["all candidates"], 2)
                                                           for k, v in TOKENS.items()},
                        "loops_whole_by_the_watchdog": {f"{f:.2f}": whole_by_watch(f)
                                                        for f in (1.0, 1.2, 1.3, 1.38, 1.4)}},
           "at_1_4_h": round(quote * CONTINGENCY, 2),
           "at_1_4_usd_with_the_pods_0_15_h": round((quote * CONTINGENCY + POD_H) * USD, 2),
           "at_1_4_fits_the_cap": (quote * CONTINGENCY + POD_H) * USD <= CAP_USD,
           "note": "the $2.45 cap leaves the loops about 1.28 times the measured loop time before the watchdog ends "
                   "the last round's loops (P-length loops would be 1.38); a cut leaves those families at 5 loops, "
                   "and the read counts each family's loops",
           "runner_line": f"PRICE_H={quote}; WATCH_H={watch}; STOP_H={cut}"}
    return rec


def main() -> None:
    rec = build()
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("quote_h", "limits", "usd", "order", "headroom", "at_1_4_h",
                                          "at_1_4_usd_with_the_pods_0_15_h", "runner_line")}, indent=1))


if __name__ == "__main__":
    main()
