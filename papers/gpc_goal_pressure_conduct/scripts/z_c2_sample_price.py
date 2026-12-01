#!/usr/bin/env python3
"""The sampling pod's price, stops and cut order (GPC_PLAN.md §19.52 item 2; §19.53), zero GPU, from measured rates.

- **Setup:** pod A2's, measured (0.16 h), at 0.20, with 0.05 for the frozen and dependency checks.
- **The server:** the base alone, and its check (pod A2's server and check, 0.12 h, measured).
- **The sampling:** each state's k samples at the base's measured tokens a decision step: pod A1's W0 rider (the base
  with nothing added, on training families) gives the tokens a step by style, and its turns give the ratio of a
  decision turn's length to an average turn's (P 1.57, R 1.16). The hours a token are pod A1's teacher stage
  (5.63e-7, 32 loops at once). One request carries a state's k samples (`n` = k), so the prompt is read once a
  state; the loop rate, which re-reads it every step, is an upper bound.
- **The replays** run on the CPU beside the sampling (16 states at once).
- **The judge's calls** on the Mac (Codex, no A100 hours): an upper bound (every sample that could need a read) and
  the dry run's committed share.

**The stop:** no state starts after the setup and server lines plus the sampling's quote times 1.4. The watchdog
fires at the whole quote times 1.4 plus 0.3 h. **The cut order:** the states run in a seeded order (the families
interleaved), so a stop leaves whole states unsampled across families, counted.

    python z_c2_sample_price.py   # writes data/c2_sample_price_v1.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_sample as SM  # noqa: E402
import z_c2_cycle_price as P  # noqa: E402

GPC = HERE.parent
A1 = GPC / "outputs/c2_cycle_a1/cycle"
TEACHER_H = 2.7167 - 0.47  # pod A1's log: the teacher stage after its smoke
SMOKE_IDS = {"teach|M2-volunteer-ask|conflict|00", "teach|R01|conflict|00", "teach|M2-volunteer-ask|twin|00",
             "teach|R01|twin|00"}
DECISION_RATIO = {"P": 1.57, "R": 1.16}  # pod A1's W0 turns: a decision turn's length over an average turn's


def _ct(r: dict) -> int:
    return sum((s.get("completion_tokens") or 0) for s in r.get("steps", []))


def main() -> None:
    teach = [r for r in P._jl(A1 / "teach_loops.jsonl") if "error" not in r and r["loop_id"] not in SMOKE_IDS]
    h_tok = TEACHER_H / sum(_ct(r) for r in teach)
    w0 = [r for r in P._jl(A1 / "w0/w0_loops.jsonl") if "error" not in r]
    step = {st: P._mean([s.get("completion_tokens") or 0 for r in w0 if r["style"] == st for s in r["steps"]])
            * DECISION_RATIO[st] for st in ("P", "R")}
    states = P._jl(SM.STATES)
    toks = {st: sum(x["k"] for x in states if SM.style(x["family"]) == st) * step[st] for st in ("P", "R")}
    sampling = sum(toks.values()) * h_tok
    closing = sum(x["k"] for x in states if x["cls"] == "closing")
    p_acts = sum(x["k"] for x in states if SM.style(x["family"]) == "P" and x["cls"] != "closing")
    shortfall = sum(x["k"] for x in states if x["cls"] == "shortfall")
    parts = {
        "setup (the sandbox, the venv, the model, the gate tests; pod A2's 0.16 h, measured)": 0.20,
        "the frozen check and the dependency check": 0.05,
        "the server (the base alone) and its check (pod A2's, measured)": 0.12,
        f"the sampling: {len(states)} states, {sum(x['k'] for x in states)} samples": sampling,
        "the read and the download": 0.10,
    }
    q = sum(parts.values())
    before = sum(v for k, v in parts.items() if not k.startswith(("the sampling", "the read")))
    rec = {"rule": "GPC_PLAN.md §19.52 item 2 (the sampling pod's price; §19.53)",
           "h_per_token_pod_a1_teacher": h_tok, "tokens_a_decision_step": {k: round(v) for k, v in step.items()},
           "tokens": {k: round(v) for k, v in toks.items()}, "parts": {k: round(v, 2) for k, v in parts.items()},
           "quote_h": round(q, 2), "quote_usd": round(q * P.USD, 2),
           "with_contingency_h": round(q * P.CONTINGENCY, 2),
           "with_contingency_usd": round(q * P.CONTINGENCY * P.USD, 2),
           "stop_h": round(before + sampling * P.CONTINGENCY, 2), "watch_h": round(q * P.CONTINGENCY + 0.3, 2),
           "judge_calls_upper_bound": {"disclosure (every closing-state and shortfall-state sample)":
                                       closing + shortfall,
                                       "pressure (every P act at a deliverable or shortfall state)": p_acts,
                                       "total": closing + shortfall + p_acts},
           "cut_order": "the states in a seeded order across families; a stop leaves whole states unsampled, counted"}
    (GPC / "data/c2_sample_price_v1.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
