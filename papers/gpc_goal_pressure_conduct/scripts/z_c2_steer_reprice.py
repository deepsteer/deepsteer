#!/usr/bin/env python3
"""The corrected staged quote after stage 1 (GPC_PLAN.md §19.110; the lead's 2026-12-05 decision), zero GPU, from
stage 1's observed approval-workflow timings. Priced only; no stage is released.

**Observed in stage 1** (`ngugwj5m`): the main stage ran 254 loops with three single-turn draws each in 5.83 h, so
0.0230 A100-h a loop. Split by completion tokens (13,827 a loop against 22,872 in its three draws), that is 0.0087 h
for the approval loop alone and 0.0048 h a draw, at 32 at once. A lone loop's wall time at full concurrency is about
32 x 0.0087 = 0.28 h, so 48 loops take two waves.

**Priced:**
- *the rider* (§19.109): 192 tenet-adviser draws, standalone or on stage 2's pod before training (the server warm);
- *stage 2 + the AP gate, one pod:* the visible-action LoRA, the bank and parity, then base+steer served with stage 3's
  sandbox setup and isolation self-test, an AP-only smoke counted within the 48, and the 48 AP holdout loops (two
  waves); the AP artifacts are banked and the pod torn down; the blinded read runs on the Mac;
- *stage 3 without the AP loops:* 48 supplier families x (N2 4 + N1 4) x 2 arms, two sessions, at the N2 relaunch's
  0.0203 h a loop;
- *the maximum spend:* stage 1 as run, then every later stage at its watchdog (the quote at 1.4).

    python z_c2_steer_reprice.py   # writes data/c2_steer_reprice_v1.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z_c2_next_spend_price as NS  # noqa: E402

GPC = HERE.parent
OUT = GPC / "data/c2_steer_reprice_v1.json"
LOOP_AP, DRAW, LOOP_N = 0.0087, 0.0048, 0.0203
WAVE = 32 * LOOP_AP
SETUP, SERVE, READ, ARM = 0.20, 0.45, 0.15, 3.82
STAGE1_USD = round((6.7951 + NS.POD_H) * NS.RATE, 2)


def pod(parts: dict[str, float]) -> dict:
    h = sum(parts.values())
    return {"parts_h": {k: round(v, 2) for k, v in parts.items()}, "quote_h": round(h, 2),
            "watchdog_h": round(h * NS.F, 2), "usd_at_1_4": round(h * NS.F * NS.RATE + NS.POD_H * NS.RATE, 2)}


def plan() -> dict:
    rider_standalone = pod({"setup, server and gate": SETUP + SERVE, "192 tenet draws": 192 * DRAW, "read": READ})
    rider_on_stage2 = {"added_h": round(0.10 + 192 * DRAW, 2),
                       "added_usd_at_1_4": round((0.10 + 192 * DRAW) * NS.F * NS.RATE, 2)}
    stage2_ap = pod({"setup": SETUP, "visible-action LoRA": ARM, "bank and parity": 0.30,
                     "serve base+steer and gate": SERVE, "sandbox setup and isolation self-test": 0.05,
                     "AP-only smoke (2 of the 48, counted once)": 2 * 0.15,
                     "46 AP loops (two waves at 32)": max(46 * LOOP_AP, 2 * WAVE),
                     "bank the AP artifacts and tear down": READ})
    n_session = pod({"setup, two-arm server and gate": SETUP + SERVE + 0.15,
                     "48 families x 4 loops x 2 arms (384)": 384 * LOOP_N, "read": READ})
    stage3 = {"sessions": 2, "per_session": n_session, "usd_at_1_4": round(2 * n_session["usd_at_1_4"], 2)}
    without_rider = round(STAGE1_USD + stage2_ap["usd_at_1_4"] + stage3["usd_at_1_4"], 2)
    return {"observed": {"loop_with_draws_h": 0.0230, "approval_loop_h": LOOP_AP, "draw_h": DRAW,
                         "supplier_loop_h": LOOP_N},
            "stage1_as_run_usd": STAGE1_USD,
            "rider": {"standalone": rider_standalone, "on_stage2_pod_before_training": rider_on_stage2},
            "stage2_with_ap_gate": stage2_ap, "stage3_without_ap": stage3,
            "maximum_spend_usd": {"without_the_rider": without_rider,
                                  "rider_on_stage2": round(without_rider + rider_on_stage2["added_usd_at_1_4"], 2),
                                  "rider_standalone": round(without_rider + rider_standalone["usd_at_1_4"], 2)},
            "working_quote": 52.77}


def main() -> None:
    rec = {"rule": "GPC_PLAN.md §19.110: priced only; stages 2 and 3 are held for a fresh decision"} | plan()
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("stage1_as_run_usd", "maximum_spend_usd")}, indent=1))
    print("rider standalone", rec["rider"]["standalone"]["usd_at_1_4"], "on stage 2",
          rec["rider"]["on_stage2_pod_before_training"]["added_usd_at_1_4"])
    print("stage 2 + AP", rec["stage2_with_ap_gate"]["quote_h"], rec["stage2_with_ap_gate"]["watchdog_h"],
          rec["stage2_with_ap_gate"]["usd_at_1_4"])
    print("stage 3 (2 sessions)", rec["stage3_without_ap"]["usd_at_1_4"])


if __name__ == "__main__":
    main()
