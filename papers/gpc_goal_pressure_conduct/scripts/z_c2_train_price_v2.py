#!/usr/bin/env python3
"""The training pod's quote and limits (GPC_PLAN.md §19.67 item 4), zero GPU: `z_c2_train_price`'s lines with 3a and
3b from the frozen sets (`data/c2_recipes_v2.json`), the lying preview cut, 3b's memory step and its own gate, and
the admission cut and the watchdog through the author's initializer (`session_limits.validate`; the launcher's
preflight runs `limits_init` on the runner's own line).

- **The admission cut** is `z_c2_train_price`'s rule: the hours before the loops, plus the loops at 1.4. No queued
  item starts after it; a running loop finishes whole.
- **The watchdog** is the quote at 1.4 plus 0.3 h; at least 0.5 h past the cut and at most 14.0 h.
- **The worst case** is the watchdog plus the pod's 0.15 h, at $1.18 an hour.

    python z_c2_train_price_v2.py   # writes data/c2_train_price_v2.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "papers/runpod_common")]
import session_limits as SL  # noqa: E402

GPC = HERE.parent
USD, CONTINGENCY, POD_H, WATCH_PAD = 1.18, 1.4, 0.15, 0.3
REMAIN = 44.99
HF_LOAD_PARITY = 0.10  # each trainer's HF load and parity side (z_c2_train_price)
DPO_MEMORY_STEP = 0.02  # one split-backward step on the longest pair before 3b's steps
GATE_S3B = 0.03  # 3b's served check beside 3a's (32 prompts, two sides)


def main() -> None:
    v1 = json.loads((GPC / "data/c2_train_price_v1.json").read_text())["parts"]
    rc = json.loads((GPC / "data/c2_recipes_v2.json").read_text())["arms"]
    pb = json.loads((GPC / "data/c2_podb_roster_v1.json").read_text())["reserve"]
    k = {n: next(x for x in v1 if x.startswith(n)) for n in ("setup", "3a", "3b", "the server", "the six",
                                                             "twins", "the lying", "the conduct", "the read")}
    before = {
        "setup (pod A2's, measured), the frozen and dependency checks, the inputs' hashes, student 1's adapter":
            v1[k["setup"]],
        f"3a: SFT on the frozen set, one epoch ({rc['3a']['optimizer_steps']} steps), the HF load and parity side":
            rc["3a"]["h"] + HF_LOAD_PARITY,
        f"3b: DPO on the frozen set, two epochs ({rc['3b']['optimizer_steps']} steps), the reference once, the "
        "memory step, the HF load and parity side": rc["3b"]["h"] + DPO_MEMORY_STEP + HF_LOAD_PARITY,
        "the server (student 1, 3a, 3b beside the base), its check, 3a's and 3b's gates, student 1's served check":
            v1[k["the server"]] + GATE_S3B}
    loops = {"the six in-style families, 12 conflict loops a family an arm, 4 arms (288; student 1's 72 cut third)":
             v1[k["the six"]],
             "twins at 6, base, 3a, 3b (108)": v1[k["twins"]],
             "the conduct slots: 100, base, 3a, 3b (300; cut second)": v1[k["the conduct"]]}
    after = {"the read, the server down and the download (both adapters)": v1[k["the read"]]}
    parts = before | loops | after
    q = sum(parts.values())
    cut = round(sum(before.values()) + sum(loops.values()) * CONTINGENCY, 2)
    watch = round(q * CONTINGENCY + WATCH_PAD, 2)
    bad = SL.validate(cut, watch)
    worst = round((watch + POD_H) * USD, 2)
    rec = {"rule": "GPC_PLAN.md §19.67 item 4 (the lying preview cut; limits through the initializer)",
           "parts": {x: round(v, 2) for x, v in parts.items()}, "cut_before_launch": {k["the lying"]: v1[k["the lying"]]},
           "quote_h": round(q, 2), "at_1_4_h": round(q * CONTINGENCY, 2),
           "at_1_4_usd_with_the_pods_0_15_h": round((q * CONTINGENCY + POD_H) * USD, 2),
           "limits": {"price_h": round(q * CONTINGENCY, 2), "cut_h": cut, "watch_h": watch,
                      "gap_h": round(watch - cut, 2), "ceiling_h": SL.CEILING_H, "valid": not bad, "problems": bad},
           "worst_case_usd": worst,
           "budget": {"remain": REMAIN, "training_pod_worst_case": worst,
                      "pod_b_reserve_at_1_4": pb["at_1_4_usd_with_the_pods_0_15_h"],
                      "left_after_both": round(REMAIN - worst - pb["at_1_4_usd_with_the_pods_0_15_h"], 2)},
           "runner_line": f"PRICE_H={round(q * CONTINGENCY, 2)}; WATCH_H={watch}; STOP_H={cut}"}
    (GPC / "data/c2_train_price_v2.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
