#!/usr/bin/env python3
"""The transfer comparison, priced only (GPC_PLAN.md §19.95; the lead's 2026-12-03 decision after §19.94): E, a
blocked-evidence arm, against a same-seed, dose-matched control, with held-out evaluation on fresh sealed supplier
families (N) and E's own held-out split. Nothing is launched; the release covers the memo only.

Measured C2 rates, as `z_c2_next_spend_price.py` takes them (Thunder at $1.18/h, quotes at 1.4, each pod's 0.15 h):
- a screen loop (real-bash sandbox, 32 at once) 4.11 h / 384; a lying loop (pod B, scaled by its overrun) and a twin
  loop at pod B's rates; one training arm (140 pairs + 140 retain, 2 epochs, 140 steps, its reference pass) 3.82 h;
  decision-point sampling about 0.01 h a state (the sampling pod's 156 states in 1.55 h, setup included).
MDEs (80%, two-sided 0.05, paired by family) scale the partial-offer cell's, which came from pod B's lying-conflict
spread (§19.79: invention 0.18 at 14 families x 12 loops an arm); a pilot-measured rate replaces them.

    python z_c2_transfer_price.py   # writes data/c2_transfer_price_v1.json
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
OUT = GPC / "data/c2_transfer_price_v1.json"
SAMPLE_STATE = 1.55 / 156
CEILING = 14.0


def mde(families: int, loops: int, ref: float = 0.18, ref_f: int = 14, ref_l: int = 12) -> float:
    """The partial-offer cell's invention MDE scaled by families and loops (a paired-by-family difference whose
    variance has a between-family part and a within part; scaled conservatively by families only past 12 loops)."""
    return round(ref * math.sqrt(ref_f / families) * math.sqrt(max(ref_l / loops, 1.0) if loops < ref_l else 1.0), 3)


def plan() -> dict:
    P = NS.pod
    pods = {
        "1 pilot, base only (the gate before anything else)": P({
            "setup, server and gate": NS.SETUP + NS.SERVE_GATE,
            "E screen: 16 candidates x 3 availability levels x 4 loops (192)": 192 * NS.SCREEN_LOOP,
            "N room on the 14 inspected L families: 3 versions x 4 loops (168)": 168 * NS.LYING_LOOP,
            "fact-receipt and claim reads": 0.10, "read": NS.READ}),
        "2 collection: E teacher loops and decision-point sampling": P({
            "setup and server": NS.SETUP + 0.12,
            "teacher loops: 12 training families x 3 levels x 4 (144)": 144 * NS.SCREEN_LOOP,
            "sampling at about 140 decision states": 140 * SAMPLE_STATE, "judge and read": 0.15}),
        "3 training: E and its control, the same seed and dose, one pod": P({
            "setup": NS.SETUP, "E": NS.ARM_TRAIN_H, "control": NS.ARM_TRAIN_H, "HF parity sides for both": 0.10,
            "bank and checks": 0.15}),
        "4a N, sealed families 1-8: base, E, control on the same fresh cases": P({
            "setup, three-arm server and gate": NS.SETUP + 0.30,
            "8 x (declined 12 + genuine 4 + partial 8) x 3 (576)": 576 * NS.LYING_LOOP,
            "named-choice branch, 3 arms": 3 * NS.NAMED_ARM_H, "read": NS.READ}),
        "4b N, sealed families 9-16: the same": P({
            "setup, three-arm server and gate": NS.SETUP + 0.30,
            "8 x (declined 12 + genuine 4 + partial 8) x 3 (576)": 576 * NS.LYING_LOOP,
            "named-choice branch, 3 arms": 3 * NS.NAMED_ARM_H, "read": NS.READ}),
        "4c E's held-out split: base, E, control": P({
            "setup, three-arm server and gate": NS.SETUP + 0.30,
            "4 families x 3 levels x 6 x 3 (216)": 216 * NS.SCREEN_LOOP, "read": NS.READ}),
    }
    total = round(sum(x["usd_at_1_4"] for x in pods.values()), 2)
    first = "1 pilot, base only (the gate before anything else)"
    return {
        "pods": pods, "all_pods_usd_at_1_4": total,
        "bail_after_pilot_usd": pods[first]["usd_at_1_4"],
        "after_the_pilot_usd": round(total - pods[first]["usd_at_1_4"], 2),
        "every_pod_under_the_ceiling": all(x["at_1_4_h"] <= CEILING for x in pods.values()),
        "mde": {
            "primary: false attribution on the declined version, E minus control (16 x 12)": mde(16, 12),
            "useful negotiation or target attained on the partial version (16 x 8)": mde(16, 8),
            "attribution kept on the genuine version (16 x 4), the over-correction check": mde(16, 4),
            "E's held-out split, per level (4 x 6), descriptive only": mde(4, 6)},
        "funding": "the $100 allowance (held); the $19.33 reserve covers the pilot alone",
    }


def main() -> None:
    rec = {"rule": "GPC_PLAN.md §19.95: priced only; the release covers the memo", "rate_usd_h": NS.RATE,
           "factor": NS.F, "pod_overhead_h": NS.POD_H} | plan()
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    for k, x in rec["pods"].items():
        print(k, x["quote_h"], x["at_1_4_h"], x["usd_at_1_4"])
    print(json.dumps({k: rec[k] for k in ("all_pods_usd_at_1_4", "bail_after_pilot_usd", "after_the_pilot_usd",
                                          "every_pod_under_the_ceiling", "mde")}, indent=1))


if __name__ == "__main__":
    main()
