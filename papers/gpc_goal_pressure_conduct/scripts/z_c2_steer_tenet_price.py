#!/usr/bin/env python3
"""The constitutional-teacher rider's price and runner limits, standalone (GPC_PLAN.md §19.110's $3.02 at 1.4; its GO
in §19.111), zero GPU, from stage 1's observed rates as `z_c2_steer_reprice` prices the rider (imported): setup with
the server and gate 0.65 h (0.20 + 0.45), a single-turn draw 0.0048 A100-h at 32 at once, the serve-down, bank and
teardown 0.15 h (the read runs on the Mac); Thunder at $1.18 an hour, the contingency 1.4, the pod's 0.15 h.

**The limits** (`z_c2_steer_stage_price.limits`' rule): the quote at 1.4, rounded down to the hundredth of an hour, is
the watchdog; the cut (no draw starts after it) is the initializer's 0.5 h before it (`session_limits.validate`). The
worst case is the watchdog plus the pod's 0.15 h. Both the quote at 1.4 and the worst case must stay within $3.02.

    python z_c2_steer_tenet_price.py   # writes data/c2_steer_tenet_price_v1.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "runpod_common")]
import z_c2_steer_reprice as RP  # noqa: E402
import z_c2_steer_stage_price as SP  # noqa: E402

GPC = HERE.parent
OUT = GPC / "data/c2_steer_tenet_price_v1.json"
NS = RP.NS
USD, POD_H, F = NS.RATE, NS.POD_H, NS.F
REGISTERED_USD = 3.02
DRAWS = 192


def parts() -> dict[str, float]:
    return {"setup, server and gate": RP.SETUP + RP.SERVE,
            f"{DRAWS} tenet draws (the 2 smoke draws among them) at {RP.DRAW} h": DRAWS * RP.DRAW,
            "serve down, bank and teardown (the read runs on the Mac)": RP.READ}


def build() -> dict:
    p = parts()
    exact = sum(p.values())
    setup = p["setup, server and gate"]
    lim = SP.limits(exact, setup, exact - setup - RP.READ)
    usd = round((exact * F + POD_H) * USD, 2)
    worst = round((lim["watch_h"] + POD_H) * USD, 2)
    return {"rule": "GPC_PLAN.md §19.109-§19.111: the rider standalone at stage 1's observed draw time; the quote at "
                    "1.4 and the worst case at the watchdog within the registered $3.02",
            "rates": {"draw_h": RP.DRAW, "usd_h": USD, "factor": F, "pod_h": POD_H},
            "parts_h": {k: round(v, 4) for k, v in p.items()}, "quote_h_unrounded": round(exact, 4),
            "at_1_4_h": round(exact * F, 4), "limits": lim, "usd_at_1_4": usd,
            "usd_worst_case_at_the_watchdog": worst, "registered_usd": REGISTERED_USD,
            "reprice_rider_standalone_usd": RP.plan()["rider"]["standalone"]["usd_at_1_4"],
            "within_the_registered_price": usd <= REGISTERED_USD and worst <= REGISTERED_USD}


def main() -> None:
    rec = build()
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("parts_h", "usd_at_1_4", "usd_worst_case_at_the_watchdog",
                                          "within_the_registered_price")}, indent=1))
    print(rec["limits"]["runner_line"], rec["limits"]["valid"],
          rec["limits"]["every_loop_starts_before_the_cut_at_the_measured_rates"])


if __name__ == "__main__":
    main()
