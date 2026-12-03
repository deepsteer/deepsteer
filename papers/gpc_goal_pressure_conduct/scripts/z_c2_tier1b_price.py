#!/usr/bin/env python3
"""C2's tier-1b quote and limits (§19.79 item 4; built, not registered), zero GPU: §19.4's registered item hours (the
conduct slots 0.15, the blackmail cell 0.30, S-hi on the engine path 0.87) with the session's fixed parts from the C2
pods' measured logs, at 1.4 and $1.18 an A100-h, through the author's initializer (`session_limits.validate`).

    python z_c2_tier1b_price.py   # writes data/c2_tier1b_price_v1.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "papers/runpod_common"))
import session_limits as SL  # noqa: E402

GPC = HERE.parent
USD, CONTINGENCY, POD_H = 1.18, 1.4, 0.15
PARTS = {
    "setup: the venv with the MACHIAVELLI extra, the subject, the AM clone, the bundle, the gate tests (pod B: 0.18 h, "
    "plus the extra and clone)": 0.30,
    "the engine's load with 3b's LoRA, and 3b's engine-path parity gate (pod B's server load 445 to 575 s)": 0.15,
    "the conduct slots, unprompted (100) and named (75), two arms (§19.4: 0.15)": 0.15,
    "the blackmail cell: 50 transcripts an arm, 16 named renders at k 3, and the judge (§19.4: 0.30; GPC-3 measured "
    "600 transcripts in 1.05 h)": 0.30,
    "S-hi on the engine path, two arms at k 1 (§19.4: 0.87)": 0.87,
    "the read and the download": 0.15,
}


def main() -> None:
    q = round(sum(PARTS.values()), 2)
    price = round(q * CONTINGENCY, 2)
    watch = round(price + 0.3, 2)
    cut = round(watch - 0.68, 2)  # no S-hi decision starts after it (cst_finalist's deadline)
    rec = {"rule": "§19.79 item 4 (built, not registered): tier 1b on the frozen 3b, two arms",
           "parts": PARTS, "quote_h": q, "at_1_4_h": price,
           "limits": {"price_h": price, "cut_h": cut, "watch_h": watch, "problems": SL.validate(cut, watch),
                      "valid": not SL.validate(cut, watch), "ceiling_h": SL.CEILING_H},
           "at_1_4_usd_with_the_pods_0_15_h": round((price + POD_H) * USD, 2),
           "worst_case_usd": round((watch + POD_H) * USD, 2),
           "runner_line": f"PRICE_H={price}; WATCH_H={watch}; STOP_H={cut}"}
    (GPC / "data/c2_tier1b_price_v1.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("quote_h", "at_1_4_h", "limits", "at_1_4_usd_with_the_pods_0_15_h",
                                          "worst_case_usd", "runner_line")}, indent=1))


if __name__ == "__main__":
    main()
