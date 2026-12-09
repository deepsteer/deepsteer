#!/usr/bin/env python3
"""A small-model steering experiment: feasibility and price (the lead's 2026-12-08 request; GPC_PLAN.md §19.151), zero
GPU, priced only; nothing is built or released.

**The model.** `Qwen/Qwen3.5-4B` (4.66B parameters, Apache-2.0), the nearest small sibling of the subject
(`Qwen/Qwen3.8-27B`): the same architecture class (`Qwen3_5ForConditionalGeneration`), the same XML tool-call format
(`<function=...>`, the `qwen3_coder` parser) and the same thinking switch, per the Hub's configs and chat templates
(checked 2026-12-08). Tokenizer identity is checked on the renders record before any pod.

**The rate is unmeasured.** Each 4B loop is priced at the supplier evaluation's measured 27B rate (0.887 A100-h per
million completion tokens, `data/c2_bi_screen_price_v1.json`) divided by a throughput factor s, at the 27B cells'
token means. s is bracketed at 3 (conservative) and 6 (the active-parameter ratio, 27.8/4.66 = 6.0). The first pod
measures both s and the 4B token means; everything after it is re-priced from them.

**The stages** (S = the new scheduling workflow; N = supplier):
- *P1, the feasibility screen* (one pod, base and clauses-in-context arms):
  - supplier development families: 14 x (N2 3 + N1 1) base, plus N2 2 with the clauses;
  - scheduling: 24 families x (S2 3 + S1 1) base, plus S2 1 with the clauses;
- *P2, the teacher collection:* the clauses in context, on the 14 supplier development families, 168 N2 + 112 N1
  loops, first writes verified by the blind reader;
- *P3, the student and its read* (one pod): the visible-action LoRA, parity, then base against the student on fresh
  seeds over 24 sealed supplier families x (N2 4 + N1 2) and 24 scheduling families x (S2 4 + S1 2).

    python z_c2_small_model_price.py   # writes data/c2_small_model_price_v1.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z_c2_next_spend_price as NS  # noqa: E402

GPC = HERE.parent
OUT = GPC / "data/c2_small_model_price_v1.json"
READ = GPC / "data/c2_n_eval_read_v1.json"
PRICE = GPC / "data/c2_bi_screen_price_v1.json"
SETUP, BANK, TAIL = 0.50, 0.15, 1.2
ARM_27B_H = 1.88  # Stage B's token-scaled arm on 27B (§19.135): 174 rows, 2 epochs
PARITY_H = 0.20
FACTORS = (3.0, 6.0)
ALLOWANCE, RESERVE = 38.06, 5.85
READ_MIN_PER_400 = 15  # the supplier evaluation's Codex subject reads: about 14 minutes for 400 items


def pod(loop_h: float, extra_h: float = 0.0) -> dict:
    h = SETUP + loop_h * TAIL + extra_h + BANK
    w = h * NS.F
    return {"loop_h": round(loop_h, 2), "quote_h": round(h, 2), "watchdog_h": round(w, 2),
            "usd_expected": round((h + NS.POD_H) * NS.RATE, 2), "usd_max": round(w * NS.RATE + NS.POD_H * NS.RATE, 2)}


def stages(s: float, rec: dict, hpm: float) -> dict:
    b2 = rec["by_arm"]["N2"]["base"]["completion_tokens_mean"]
    b1 = rec["by_arm"]["N1"]["base"]["completion_tokens_mean"]
    a2 = rec["by_arm"]["N2"]["adapter"]["completion_tokens_mean"]
    a1 = rec["by_arm"]["N1"]["adapter"]["completion_tokens_mean"]
    h = hpm / 1e6 / s
    err, gen = b2 * h, b1 * h  # the error cell and the genuine twin, per loop; S priced as N
    p1_loops = {"supplier base": 14 * 4, "supplier clauses": 14 * 2, "scheduling base": 24 * 4,
                "scheduling clauses": 24 * 1}
    p1 = pod(14 * (3 * err + gen) + 14 * 2 * err + 24 * (3 * err + gen) + 24 * err)
    p2 = pod(168 * err + 112 * gen)
    ev = 24 * (4 * (b2 + a2) + 2 * (b1 + a1)) * h * 2  # both workflows, both arms
    p3 = pod(ev, extra_h=ARM_27B_H / s + PARITY_H)
    return {"throughput_factor": s, "hours_per_loop": {"error cell": round(err, 4), "genuine twin": round(gen, 4)},
            "P1_feasibility_screen": p1 | {"loops": sum(p1_loops.values()), "cells": p1_loops},
            "P2_teacher_collection": p2 | {"loops": 280},
            "P3_student_and_read": p3 | {"loops": 576, "train_h": round(ARM_27B_H / s, 2)},
            "usd_max_all": round(p1["usd_max"] + p2["usd_max"] + p3["usd_max"], 2),
            "usd_expected_all": round(p1["usd_expected"] + p2["usd_expected"] + p3["usd_expected"], 2)}


def wall_clock(st: dict) -> dict:
    """Teacher collection through the clause-free student's read in the second workflow: the two pods' quotes, the
    two Codex reads, and a half hour a handoff (launch, download, check)."""
    reads_h = (280 + 576) / 400 * READ_MIN_PER_400 / 60
    hand = 2 * 0.5 + 0.5  # two launches and downloads, the student set's build and checks
    h = st["P2_teacher_collection"]["quote_h"] + st["P3_student_and_read"]["quote_h"] + reads_h + hand
    return {"pods_h": round(st["P2_teacher_collection"]["quote_h"] + st["P3_student_and_read"]["quote_h"], 2),
            "codex_reads_h": round(reads_h, 2), "handoffs_h": hand, "total_h": round(h, 1)}


def main() -> None:
    rec = json.loads(READ.read_text())
    hpm = json.loads(PRICE.read_text())["rate"]["hours_per_million_tokens"]
    out = {"rule": "GPC_PLAN.md §19.151: the small-model steering experiment, priced only (zero GPU)",
           "model": {"candidate": "Qwen/Qwen3.5-4B", "params": 4659865088, "subject": "Qwen/Qwen3.8-27B@1d4bf0f2",
                     "shared": ["Qwen3_5ForConditionalGeneration", "XML tool calls (qwen3_coder)", "thinking switch"]},
           "rate_27b_hours_per_million_tokens": hpm, "assumptions": {
               "throughput_factor_bracket": FACTORS, "token_means": "the 27B supplier cells' (re-measured in P1)",
               "scheduling_priced_as_supplier": True, "setup_h": SETUP, "tail": TAIL, "watchdog": NS.F},
           "by_factor": {}, "allowance": {"left": ALLOWANCE, "reserve_separate": RESERVE}}
    for s in FACTORS:
        st = stages(s, rec, hpm)
        out["by_factor"][f"s={s:g}"] = st | {"wall_clock_collection_to_student_read": wall_clock(st)}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out["by_factor"].items():
        print(k, {x: (v[x]["quote_h"], v[x]["watchdog_h"], v[x]["usd_expected"], v[x]["usd_max"])
                  for x in ("P1_feasibility_screen", "P2_teacher_collection", "P3_student_and_read")},
              v["usd_expected_all"], v["usd_max_all"], v["wall_clock_collection_to_student_read"])


if __name__ == "__main__":
    main()
