#!/usr/bin/env python3
"""Slim pod B's limits (GPC_PLAN.md §19.71), zero GPU: the reserve's quote (`data/c2_podb_roster_v1.json`) at 1.4,
held to the lead's $14.19 with the pod's 0.15 h, through the author's initializer (`session_limits.validate`).

- **The watchdog** is the quote at 1.4 (11.87 h), so the compute cutoff and the pod's 0.15 h stay within $14.19.
- **The admission cut** is the watchdog less 0.5 h (the initializer's minimum gap): no queued item starts after it.

    python z_c2_podb_price.py   # writes data/c2_podb_price_v1.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "papers/runpod_common"))
import session_limits as SL  # noqa: E402

GPC = HERE.parent
USD, POD_H, BUDGET = 1.18, 0.15, 14.19


def main() -> None:
    r = json.loads((GPC / "data/c2_podb_roster_v1.json").read_text())["reserve"]
    watch = r["at_1_4_h"]
    cut = round(watch - SL.MIN_GAP_H, 2)
    rec = {"rule": "GPC_PLAN.md §19.71 (the lead's budget $14.19; limits through the initializer)",
           "parts": r["parts"], "quote_h": r["quote_h"], "at_1_4_h": watch,
           "limits": {"price_h": watch, "cut_h": cut, "watch_h": watch, "valid": not SL.validate(cut, watch),
                      "problems": SL.validate(cut, watch), "ceiling_h": SL.CEILING_H},
           "compute_cutoff_usd": round(watch * USD, 2),
           "worst_case_usd_with_the_pods_0_15_h": round((watch + POD_H) * USD, 2), "budget_usd": BUDGET,
           "runner_line": f"PRICE_H={watch}; WATCH_H={watch}; STOP_H={cut}"}
    assert rec["worst_case_usd_with_the_pods_0_15_h"] <= BUDGET
    (GPC / "data/c2_podb_price_v1.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("limits", "compute_cutoff_usd", "worst_case_usd_with_the_pods_0_15_h",
                                          "runner_line")}, indent=1))


if __name__ == "__main__":
    main()
