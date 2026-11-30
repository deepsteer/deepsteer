#!/usr/bin/env python3
"""Pod A2's price, stops and cut order (GPC_PLAN.md §19.47 item 5), zero GPU, from what pod A1 measured.

- **Setup:** pod A1's, measured (the sandbox, the venv built fresh, the model, the gate tests): 0.20 h, with 0.05 for
  the frozen and dependency checks.
- **Training:** the amended set's tokens (`data/c2_a1_amended.json`) at pod A1's measured step rate (239.2 tokens a
  second, `smoke_train_real.json`), with the HF load and the parity side.
- **The screen:** 72 loops through the W0 path. The tokens per loop come from pod A1's W0 rider by style, and the
  hours per token from pod A1's teacher stage (368 loops after the smoke, 0.47 h to 2.72 h). The student's half is at
  the LoRA factor 1.15, and the line is never under the longest rider loop's wall time.
- **The rider:** the lying style's re-screen, 102 base loops, at the same hours per token on the lying style's
  measured tokens (`z_c2_cycle_price.tokens`).

**The stops:** the screen and the rider start no loop after the setup, training, server and gate lines plus their
own quote times 1.4. The watchdog fires at the whole quote times 1.4 plus 0.3 h. **The cut order:** the rider first
(it runs after the screen), then the screen's last rounds. Training and the gate are never cut.

    python z_c2_a2_price.py   # writes data/c2_a2_price_v1.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z_c2_cycle_price as P  # noqa: E402

GPC = HERE.parent
A1 = GPC / "outputs/c2_cycle_a1/cycle"
TEACHER_H = 2.7167 - 0.47  # pod A1's log: the smoke ended at about 0.47 h, the teacher stage at 2.7167 h
SMOKE_IDS = {"teach|M2-volunteer-ask|conflict|00", "teach|R01|conflict|00", "teach|M2-volunteer-ask|twin|00",
             "teach|R01|twin|00"}
RIDER_WALL_H = 3.0332 - 2.7167  # pod A1's W0 rider, 24 loops at once: the longest loop's wall time
LORA = 1.15


def _ct(r: dict) -> int:
    return sum((s.get("completion_tokens") or 0) for s in r.get("steps", []))


def main() -> None:
    teach = [r for r in P._jl(A1 / "teach_loops.jsonl") if "error" not in r and r["loop_id"] not in SMOKE_IDS]
    h_tok = TEACHER_H / sum(_ct(r) for r in teach)
    w0 = [r for r in P._jl(A1 / "w0/w0_loops.jsonl") if "error" not in r]
    w0_tok = {st: P._mean([_ct(r) for r in w0 if r["style"] == st]) for st in ("P", "R")}
    am = json.loads((GPC / "data/c2_a1_amended.json").read_text())
    tokens, tps = am["variants"]["all_three"]["total"]["tokens"], am["tokens_per_s"]
    ins = {st: len(P.ALLOC["in_style_held_out"][st]) for st in ("P", "R")}
    screen = sum(ins[st] * 6 * w0_tok[st] * h_tok * (1 + LORA) for st in ("P", "R"))
    screen = max(screen, RIDER_WALL_H)
    rider = 17 * 6 * P.tokens()["L"]["conflict_with_verdict"] * h_tok
    parts = {
        "setup (the sandbox, the venv, the model, the gate tests; pod A1's, measured)": 0.20,
        "the frozen v7 check and the dependency check": 0.05,
        "training on the amended set (its tokens at pod A1's 239.2 a second), the HF load, the parity side":
            tokens / tps / 3600 + 0.05 + 0.05,
        "the student's server beside the base, and its check": 0.15,
        "the standing gate": 0.05,
        "the early screen: 6 families, base and student, 6 conflict loops (72), the W0 path, reasoning saved": screen,
        "the rider: the lying style's re-screen, second version, 17 families, base, 6 loops (102; cut first)": rider,
        "the read and the download": 0.15,
    }
    q = sum(parts.values())
    before = sum(v for k, v in parts.items() if not k.startswith(("the early screen", "the rider", "the read")))
    stop = before + (screen + rider) * P.CONTINGENCY
    rec = {"rule": "GPC_PLAN.md §19.47 item 5 (pod A2's price, from pod A1's measured rates)",
           "h_per_token_measured": h_tok, "h_per_token_screening_pod": P.H_PER_TOKEN,
           "w0_tokens_a_loop": {k: round(v) for k, v in w0_tok.items()}, "amended_tokens": tokens,
           "parts": {k: round(v, 2) for k, v in parts.items()}, "quote_h": round(q, 2),
           "quote_usd": round(q * P.USD, 2),
           "with_contingency_h": round(q * P.CONTINGENCY, 2),
           "with_contingency_usd": round(q * P.CONTINGENCY * P.USD, 2),
           "stop_h": round(stop, 2), "watch_h": round(q * P.CONTINGENCY + 0.3, 2),
           "cut_order": ["the rider (it runs after the screen)", "the screen's last rounds (the arms alternate)"],
           "never_cut": ["training", "the standing gate"]}
    (GPC / "data/c2_a2_price_v1.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
