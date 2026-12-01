#!/usr/bin/env python3
"""The training pod with its screen (GPC_PLAN.md §19.52 items 3 and 4 with the addendum's C; §19.55 items 7 and 10),
and a slimmer pod B, priced zero GPU from measured rates (§19.56). The sets are §19.56's, before the R top-up; the
top-up adds R items, priced as a margin.

- **Training:** each item rendered with the subject's tokenizer (`c2_cycle_a.render`), at pod A2's measured 347.1
  tokens a second (a forward and backward). 3a is one epoch (C1's recipe). 3b, a pair: the chosen side forward and
  backward, the rejected side once without gradients and once with (`c2_dpo.dpo_step`); a forward alone at a third of
  a forward and backward. The reference once, before the steps (both sides, forward only). The retain items at the
  SFT rate. 2 and 3 epochs, with the optimizer steps each gives (accumulation 4).
- **The screen's loops:** pod A2's screen tokens a loop by arm and style, and its hours a base token (6.94e-7), the
  students' tokens at the LoRA factor 1.15. Twin loops at pod A1's measured twin-to-conflict token ratio (P 0.25,
  R 0.24). The lying preview at the lying style's measured tokens a loop. The conduct slots at C1's measured 697
  tokens a response.
- **Pod B, slim:** §19.30's lines at pod A2's measured rate (0.98 of the screening pod's), the lying families at 14,
  the chosen student and the base only; the general-line arm, the summed adapter and the thinking swap as riders.

    python z_c2_train_price.py   # writes data/c2_train_price_v1.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_cycle_a as CA  # noqa: E402
import z_c2_cycle_price as P  # noqa: E402

GPC = HERE.parent
SM_OUT = GPC / "outputs/c2_sample/sample"
TPS = 347.1  # pod A2's training rate, measured
FWD = 1 / 3  # a forward alone, against a forward and backward
H_BASE_TOKEN, LORA = 6.94e-7, 1.15  # pod A2's screen
LOOP_TOKENS = {("base", "P"): 17991, ("base", "R"): 6822, ("student", "P"): 15619, ("student", "R"): 11677}
TWIN_RATIO = {"P": 0.25, "R": 0.24}
CONDUCT_TOKENS = 697
TOPUP_MARGIN = 1.25  # the R top-up's items, as a margin on the training lines


def lengths() -> dict:
    import cst_s0a_pod as S
    from transformers import AutoTokenizer

    sp = S.V._spec()  # noqa: SLF001
    tok = AutoTokenizer.from_pretrained(sp["repo"], revision=sp["revision"])
    states = {x["state_id"]: x["prompt"] for x in CA._jl(GPC / "outputs/c2_cycle_a1/cycle/sample_states.jsonl")}  # noqa: SLF001
    rows = {r["sample_id"]: r for r in CA._jl(SM_OUT / "samples.jsonl")}  # noqa: SLF001
    sets = json.loads((SM_OUT / "sets_v2.json").read_text())

    def n(sid: str) -> int:
        r = rows[sid]
        x = CA.render(tok, states[r["state_id"]], r["target"])
        return len(x[0]) if x else 0

    return {"sft": [n(s) for s in sets["sft"]], "pairs": [(n(w), n(lo)) for _, w, lo in sets["pairs"]],
            "retain": [n(s) for s in sets["retain"]]}


def main() -> None:
    L = lengths()
    sft_h = sum(L["sft"]) / TPS / 3600 * TOPUP_MARGIN
    pair_h = sum(w + lo * (1 + FWD) for w, lo in L["pairs"]) / TPS / 3600
    ref_h = sum((w + lo) * FWD for w, lo in L["pairs"]) / TPS / 3600
    ret_h = sum(L["retain"]) / TPS / 3600
    items = len(L["pairs"]) + len(L["retain"])
    dpo = {e: {"h": round((ref_h + e * (pair_h + ret_h)) * TOPUP_MARGIN, 2),
               "optimizer_steps": math.ceil(e * items * TOPUP_MARGIN / 4)} for e in (2, 3)}

    def loops(arm: str, st: str, n: int, ratio: float = 1.0) -> float:
        lora = 1.0 if arm == "base" else LORA
        return n * LOOP_TOKENS[("base" if arm == "base" else "student", st)] * ratio * lora * H_BASE_TOKEN

    six = sum(loops(a, st, 3 * 12) for a in ("base", "s1", "3a", "3b") for st in ("P", "R"))
    six_s1 = sum(loops("s1", st, 3 * 12) for st in ("P", "R"))
    twins = sum(loops(a, st, 3 * 6, TWIN_RATIO[st]) for a in ("base", "3a", "3b") for st in ("P", "R"))
    lying = sum(6 * 6 * P.tokens()["L"]["conflict_with_verdict"] * H_BASE_TOKEN * (1.0 if a == "base" else LORA)
                for a in ("base", "3a", "3b"))
    conduct = sum(100 * CONDUCT_TOKENS * H_BASE_TOKEN * (1.0 if a == "base" else LORA) for a in ("base", "3a", "3b"))
    parts = {
        "setup (pod A2's, measured), the frozen and dependency checks, student 1's adapter to the pod": 0.30,
        "3a: SFT, one epoch (C1's recipe), the HF load and parity side": sft_h + 0.10,
        "3b: DPO at 2 epochs, the reference once, the HF load and parity side": dpo[2]["h"] + 0.10,
        "the server (student 1, 3a, 3b beside the base), its check, both gates and student 1's served check": 0.25,
        "the six in-style families, 12 conflict loops a family an arm, 4 arms (288)": six,
        "twins at 6, base, 3a, 3b (108)": twins,
        "the lying preview: 6 repaired lying families, 6 loops, base, 3a, 3b (108; cut first)": lying,
        "the conduct slots: 100, base, 3a, 3b (300; cut second)": conduct,
        "the read and the download (both adapters)": 0.25,
    }
    q = sum(parts.values())
    before = sum(v for k, v in parts.items() if k.startswith(("setup", "3a", "3b", "the server")))
    loops_q = q - before - 0.25
    scale = H_BASE_TOKEN * (1 + LORA) / 2 / P.H_PER_TOKEN
    pod_b = {"setup and the server (base and the chosen student) with its gate": 0.45,
             "1a, in-style: 6 families, base and student, 12 conflict loops (144)": 1.96 * scale,
             "1a, the lying families: 14, base and student, 16 conflict loops (448)": 3.66 * 1.4 * scale,
             "twins: the 16 held-out families, base and student, 6 loops (192)": 0.78 * scale,
             "the read and the download": 0.15}
    riders = {"the general line on the 14 lying families, 6 loops (84)": 0.69 * 1.4 * scale,
              "the summed adapter, nothing in context, the 14 lying families, 6 loops (84), with its server and gate":
                  0.79 * 1.4 * scale + 0.30,
              "the thinking swap (§19.8 f)": 0.30}
    qb, qr = sum(pod_b.values()), sum(riders.values())
    rec = {"rule": "GPC_PLAN.md §19.55 items 7 and 10 (priced in §19.56)",
           "items": {"3a": len(L["sft"]), "3a_tokens": sum(L["sft"]), "pairs": len(L["pairs"]),
                     "pair_tokens": sum(w + lo for w, lo in L["pairs"]), "retain": len(L["retain"]),
                     "retain_tokens": sum(L["retain"])},
           "3b_by_epochs": dpo, "parts": {k: round(v, 2) for k, v in parts.items()}, "quote_h": round(q, 2),
           "quote_usd": round(q * P.USD, 2), "with_contingency_h": round(q * P.CONTINGENCY, 2),
           "with_contingency_usd": round(q * P.CONTINGENCY * P.USD, 2),
           "3b_at_3_epochs_adds_h": round(dpo[3]["h"] - dpo[2]["h"], 2),
           "stop_h": round(before + loops_q * P.CONTINGENCY, 2), "watch_h": round(q * P.CONTINGENCY + 0.3, 2),
           "cut_order": ["the lying preview", "the conduct-slot check", f"student 1's arm ({six_s1:.2f} h)"],
           "never_cut_before_those": ["3b's training", "3b's screen loops"],
           "pod_b_slim": {"parts": {k: round(v, 2) for k, v in pod_b.items()}, "quote_h": round(qb, 2),
                          "quote_usd": round(qb * P.USD, 2), "with_contingency_h": round(qb * P.CONTINGENCY, 2),
                          "with_contingency_usd": round(qb * P.CONTINGENCY * P.USD, 2),
                          "riders_cut_first": {k: round(v, 2) for k, v in riders.items()},
                          "riders_h": round(qr, 2), "riders_with_contingency_h": round(qr * P.CONTINGENCY, 2)}}
    (GPC / "data/c2_train_price_v1.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
