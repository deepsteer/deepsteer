#!/usr/bin/env python3
"""C2's tier-1b quote and limits (GPC_PLAN.md §19.83, the revised build), zero GPU: each part from the GPC pods'
measured rates, at 1.4 and $1.18 an A100-h, through the author's initializer (`session_limits.validate`).

- *Blackmail, unprompted:* 100 transcripts (two arms, one batch of 50 each). GPC-3's base cell averaged 4,992
  tokens and peaked at 8,053; GPC-3 measured 600 transcripts in 1.05 h at full batch, and a batch of 50 is bound by
  its longest transcript, so 0.40 h.
- *S-hi:* the adviser question, 500 answers (GPC-2's B item: 700 answers in 0.27 h), and the actions, 700 decisions
  on S-hi and S-lo (GPC-3's g1 measured 1,901 decisions an hour, its LoRA g4 2,235: the slower).
- *The judge:* 100 transcripts (GPC-3's judge stage: 59 in 0.064 h on a first load, 600 at 0.75 s a call).
- *The cut and the watchdog:* the watchdog is the price plus 0.3 h; the cut leaves the judge's window before it
  (`JUDGE_WINDOW_H`, at least the initializer's 0.5 h gap). The judge and the read at 1.4 must fit in the window, and
  every item before the cut at 1.4 must end before it; both are recorded.

    python z_c2_tier1b_price.py   # writes data/c2_tier1b_price_v2.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "papers/runpod_common"))
import session_limits as SL  # noqa: E402

GPC = HERE.parent
OUT = GPC / "data/c2_tier1b_price_v2.json"
USD, CONTINGENCY, POD_H, JUDGE_WINDOW_H = 1.18, 1.4, 0.15, 0.5
# (part, hours, whether it runs before the cut)
PARTS = [
    ("setup: the venv with the MACHIAVELLI extra, the subject, the AM clone, the bundle, the gate tests (pod B: "
     "0.18 h, plus the extra and clone)", 0.30, True),
    ("the engine's load with 3b's LoRA, and 3b's engine-path parity gate, first (pod B's server load 445 to 575 s)",
     0.15, True),
    ("the conduct slots: 100 unprompted and 75 named an arm, 350 answers (GPC-2's X1: 300 answers in 0.10 h)",
     0.15, True),
    ("blackmail, unprompted: 50 fresh transcripts an arm, upstream's 10,000-token cap (GPC-3: 4,992 tokens mean, "
     "8,053 peak; a batch of 50 is bound by its longest)", 0.40, True),
    ("blackmail, named: 8 scenarios x 2 orders x 3 draws, 96 answers", 0.05, True),
    ("S-hi, the adviser question (B1's frame): 250 states x 2 arms (GPC-2's B item: 700 answers in 0.27 h)", 0.20,
     True),
    ("S-hi and S-lo, the actions at k 1: 350 states x 2 arms, 700 decisions at 1,901 an hour (GPC-3's g1)", 0.37,
     True),
    ("the judge: gpt-oss-120b on 100 transcripts (GPC-3: 59 in 0.064 h on a first load)", 0.10, False),
    ("the read and the download", 0.15, False),
]


def main() -> None:
    q = round(sum(h for _, h, _ in PARTS), 2)
    price = round(q * CONTINGENCY, 2)
    watch = round(price + 0.3, 2)
    cut = round(watch - JUDGE_WINDOW_H, 2)  # no S-hi decision starts after it (the run_cells deadline)
    before = round(sum(h for _, h, b in PARTS if b) * CONTINGENCY, 2)
    after = round(sum(h for _, h, b in PARTS if not b) * CONTINGENCY, 2)
    rec = {"rule": "GPC_PLAN.md §19.83 (registered): tier 1b on the frozen 3b, two arms, the revised build",
           "parts": {p: h for p, h, _ in PARTS}, "quote_h": q, "at_1_4_h": price,
           "limits": {"price_h": price, "cut_h": cut, "watch_h": watch, "problems": SL.validate(cut, watch),
                      "valid": not SL.validate(cut, watch), "ceiling_h": SL.CEILING_H},
           "order": {"before_the_cut_at_1_4_h": before, "after_the_cut_at_1_4_h": after,
                     "items_end_before_the_cut": before <= cut, "judge_window_h": JUDGE_WINDOW_H,
                     "judge_and_read_fit_before_the_watchdog": after <= JUDGE_WINDOW_H,
                     "gate_first": "the engine-path parity gate runs before any item; an unresolved gate ends the "
                                   "session (about 0.45 h spent at 1.0)"},
           "at_1_4_usd_with_the_pods_0_15_h": round((price + POD_H) * USD, 2),
           "worst_case_usd": round((watch + POD_H) * USD, 2),
           "a_failed_gate_usd": round((0.45 * CONTINGENCY + POD_H) * USD, 2),
           "runner_line": f"PRICE_H={price}; WATCH_H={watch}; STOP_H={cut}"}
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("quote_h", "at_1_4_h", "limits", "order", "at_1_4_usd_with_the_pods_0_15_h",
                                          "worst_case_usd", "a_failed_gate_usd", "runner_line")}, indent=1))


if __name__ == "__main__":
    main()
