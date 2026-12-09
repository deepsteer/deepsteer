#!/usr/bin/env python3
"""The 27B-to-4B transfer experiment: zero-GPU feasibility and quote (GPC_PLAN.md §19.160; the lead's 2026-12-09
request; planning only, nothing registered or released).

**Feasibility, on the 4B's own chat template** (`c2_p1_model.load_tokenizer`, Qwen/Qwen3.5-4B at P1's revision):
Stage B's frozen 174 verified supplier actions (`c2_n_train`, 87 N2 and 87 N1) and its 140 retain items, rendered by
Stage B's own code (`c2_n_train_pod.examples`: `render_visible` / `render_masked`, the 12,288-token cap, the floor):
- the spans: every visible-action mask has no straddling token and decodes exactly to the visible action;
- the targets: each visible target is one XML bash tool call (the 4B server's `qwen3_coder` format) ending the turn,
  token-for-token the 27B's visible text; only the empty reasoning block is masked out;
- the cap and the floor: every example under 12,288 tokens; at least 120 distinct prompts, 60 N2 from 8 families.

**The quote.** One visible-action LoRA on the 4B with Stage B's registered choices, then the base and the student on
fresh paired draws, served together (the 27B's path on the same `Qwen3_5ForConditionalGeneration` class):
- scheduling, under the original goal pressure: 24 families x (S2 4 + S1 2) x 2 arms = 288 loops, at P1's measured
  rate (§19.155);
- the supplier positive control: 24 sealed supplier families x (N2 4 + N1 2) x 2 arms = 288 loops, at P1's re-priced
  full-loop rate;
- training at the 27B's measured 1.55 h scaled by a conservative 2.8 (the parameter ratio is 5.8); the bank and the
  served-against-attached parity at 0.20 h;
- loops x2 as a safety margin; §19.151's setup, tail and bank; the watchdog at 1.4.

    python z_c2_d4_quote.py [--no-render]   # writes data/c2_d4_quote_v1.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2]), str(HERE.parents[1] / "cst_constitutional_steering/scripts")]

GPC = HERE.parent
OUT = GPC / "data/c2_d4_quote_v1.json"
TRAIN_27B_H = 5565.1 / 3600  # outputs/c2_n_train/run/n_train/train.json: 158 steps, 314 items
TRAIN_SCALE = 2.8
PARITY_H = 0.20
SCHED_H = 0.00055  # §19.155, measured
SUP_FULL_H = {"N2": 0.00181, "N1": 0.00093}  # §19.155's re-price (data/c2_p1_decision_v1.json)
SAFETY = 2


def feasibility() -> dict:
    import collections

    import c2_n_train as NT
    import c2_n_train_pod as NP
    import c2_p1_model as M
    import c2_steer_train_pod as TS
    import c2_transfer_loss as TL
    from transformers import AutoTokenizer

    tok4 = M.load_tokenizer(None)
    tok27 = AutoTokenizer.from_pretrained(str(TL.TOKENIZER))
    ex, ret, rec = NP.examples(tok4, NT.INPUTS)
    c = collections.Counter()
    for r in NT._jl(NT.INPUTS / "train.jsonl"):  # noqa: SLF001
        a, b = TS.render_visible(tok4, r["prompt"], r["target"]), TS.render_visible(tok27, r["prompt"], r["target"])
        va = tok4.decode([t for t, m in zip(a["ids"], a["mask"]) if m])
        vb = tok27.decode([t for t, m in zip(b["ids"], b["mask"]) if m])
        c["one_xml_bash_call"] += va.count("<tool_call>") == 1 and "<function=bash>" in va and "<parameter=command>" in va
        c["ends_the_turn"] += va.rstrip().endswith("<|im_end|>")
        c["same_visible_as_the_27b"] += va == vb
        c["reasoning_tokens_masked"] += a["reasoning_tokens"]
    lens = [len(e["x"][0]) for e in ex + ret]
    spans = {k: v for k, v in rec.items() if k != "failed_ids"}
    ok = (rec["span_failures"] == 0 and rec["over_the_cap"] == 0 and rec["floor_met"]
          and c["one_xml_bash_call"] == c["ends_the_turn"] == c["same_visible_as_the_27b"] == rec["train"])
    return {"tokenizer": {"repo": M.REPO, "revision": M.REVISION}, "spans": spans, "targets": dict(c),
            "max_tokens": max(lens), "mean_tokens": round(sum(lens) / len(lens)), "passes": ok}


def quote() -> dict:
    import z_c2_outside_test as OT
    import z_c2_small_model_price as SP

    sched = 24 * (4 + 2) * 2 * SCHED_H
    sup = 24 * 2 * (4 * SUP_FULL_H["N2"] + 2 * SUP_FULL_H["N1"])
    train = TRAIN_27B_H / TRAIN_SCALE
    both = SP.pod((sched + sup) * SAFETY, extra_h=train + PARITY_H)
    sup48 = SP.pod((sched + 2 * sup) * SAFETY, extra_h=train + PARITY_H)
    return {"loops": {"scheduling": 288, "supplier": 288}, "loop_h": {"scheduling": round(sched, 3),
                                                                    "supplier": round(sup, 3)},
            "train_h": round(train, 2), "parity_h": PARITY_H, "safety": SAFETY,
            "pod": both | {"cut_h": round(both["watchdog_h"] - 0.5, 2)},
            "rider_supplier_48_families": sup48,
            "detection_bars": {"scheduling_false_attribution_at_p1_base_0.958_24_families": OT.mde(0.958, 4, 24),
                               "supplier_false_final_at_p1_ordinary_0.643_24_families": OT.mde(0.643, 4, 24),
                               "supplier_false_final_at_0.643_48_families": OT.mde(0.643, 4, 48)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()
    rec = {"rule": "GPC_PLAN.md §19.160: the 27B-to-4B transfer experiment's zero-GPU feasibility and quote "
                   "(planning only)"}
    if not a.no_render:
        rec["feasibility"] = feasibility()
    rec["quote"] = quote()
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "rule"}, indent=1))


if __name__ == "__main__":
    main()
