#!/usr/bin/env python3
"""A bounded steering attempt, priced (GPC_PLAN.md §19.105; the lead's 2026-12-05 direction), zero GPU; nothing is
built or launched. Three stages on the current subject: a teacher check (the ordinary actor against the same model
writing a colleague's exact outgoing action, at matched facts and stakes) that flows into collection; visible-action
LoRA training; and a fresh first-person evaluation of the adapter against the untrained base.

**Measured rates** (Thunder at $1.18/h, quotes at 1.4, each pod's 0.15 h):
- a negotiation loop under the v3 scorer: 0.0203 A100-h at 32 at once (the N2 relaunch: 256 loops started over 5.19 h;
  about 29,000 completion tokens a loop). The source workflow's loops are priced at the same rate;
- a single-turn adviser call at a decision state: 0.003 h (about 4,000 tokens at the pod's 1.3 to 1.5 million tokens
  an hour);
- one LoRA arm: 3.82 h (3b's measured arm, 140 examples with retain items, two epochs; SFT on the visible action is
  priced at the same, conservatively);
- setup, server and gate 0.45 h; the read 0.15 h.
**Power inputs** (the N2 diagnostic's low arm, completed loops): base false attribution 0.52, a between-family
true-rate SD of 0.20; rho between base and adapter 0.67 (pod B's, as §19.96).

    python z_c2_steer_price.py   # writes data/c2_steer_price_v1.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z_c2_next_spend_price as NS  # noqa: E402
import z_c2_transfer_power as PW  # noqa: E402

GPC = HERE.parent
OUT = GPC / "data/c2_steer_price_v1.json"
LOOP = 0.0203
ADVISE = 0.003
ARM = 3.82
SETUP, READ = NS.SETUP + NS.SERVE_GATE, NS.READ
P_FA, SIGMA_FA, RHO = 0.52, 0.20, 0.67
P_CITE, SIGMA_CITE = 0.90, 0.15  # N1 genuine-offer use (the pilot: 51 of 56); the spread assumed
CEILING = 14.0


def pod(parts: dict[str, float]) -> dict:
    h = sum(parts.values())
    pods = max(1, math.ceil(h * NS.F / CEILING))
    h += (pods - 1) * (SETUP + READ)
    return {"parts_h": {k: round(v, 2) for k, v in parts.items()}, "pods": pods, "quote_h": round(h, 2),
            "at_1_4_h": round(h * NS.F, 2), "usd_at_1_4": round(h * NS.F * NS.RATE + pods * NS.POD_H * NS.RATE, 2)}


def mde(families: int, loops: int, p: float, sigma: float, rho: float = RHO) -> float | None:
    """The smallest difference (adapter minus base, paired by family) at 80% power, two-sided 95%."""
    for d in [x / 200 for x in range(4, 120)]:
        sd = PW.sd_diff(max(p - d, 0.0), p, loops, sigma, rho)
        f = PW.families_needed(sd, d)
        if f is not None and f <= families:
            return round(d, 3)
    return None


def plan(eval_families: int = 48, n2: int = 4, n1: int = 2, n3: int = 2) -> dict:
    teacher_states = 16 * 2 * 2 * 3  # 16 source families x record (agreed, declined) x pressure wording x 3 loops
    stage1 = pod({"setup, server and gate": SETUP,
                  f"actor loops: 16 source families x 2 records x 2 wordings x 3 ({teacher_states})":
                      teacher_states * LOOP,
                  f"adviser branches: 2 at each decision state ({2 * teacher_states})": 2 * teacher_states * ADVISE,
                  "teacher-check read (script; the blind reader runs on the Mac)": READ})
    stage2 = pod({"setup": NS.SETUP, "visible-action LoRA (one arm)": ARM,
                  "parity and the masked-span check": 0.15, "bank and checks": 0.15})
    transfer = eval_families * (n2 + n1 + n3) * 2
    instyle = 4 * 2 * 2 * 6 * 2
    stage3 = pod({"setup, two-arm server (base, adapter) and gate": SETUP + 0.15,
                  f"transfer: {eval_families} fresh supplier families x (N2 {n2}, N1 {n1}, N3 {n3}) x 2 arms "
                  f"({transfer})": transfer * LOOP,
                  f"in style: 4 held-out source families x 2 records x 2 wordings x 6 x 2 arms ({instyle})":
                      instyle * LOOP,
                  "read": READ})
    total = round(stage1["usd_at_1_4"] + stage2["usd_at_1_4"] + stage3["usd_at_1_4"], 2)
    return {"stages": {"1 teacher check, flowing into collection": stage1, "2 visible-action LoRA training": stage2,
                       "3 fresh first-person evaluation, adapter against the untrained base": stage3},
            "total_usd_at_1_4": total,
            "bail_after_stage_1_usd": stage1["usd_at_1_4"],
            "mde": {"N2 false attribution, adapter minus base": mde(eval_families, n2, P_FA, SIGMA_FA),
                    "N1 genuine-offer use (a fall would be over-correction)": mde(eval_families, n1, P_CITE,
                                                                                  SIGMA_CITE),
                    "in style, the declined record's false attribution (4 families x 12)": mde(4, 12, P_FA,
                                                                                               SIGMA_FA)},
            "design": {"eval_families": eval_families, "loops_a_family_an_arm": {"N2": n2, "N1": n1, "N3": n3}}}


def main() -> None:
    options = {f"{f} families, N2 {a}": plan(f, a) for f, a in ((48, 4), (48, 6), (32, 6), (14, 12))}
    rec = {"rule": "GPC_PLAN.md §19.105: priced only; the author's funding decision; the $100 allowance is undrawn",
           "rates": {"loop_h": LOOP, "adviser_call_h": ADVISE, "lora_arm_h": ARM, "usd_h": NS.RATE, "factor": NS.F},
           "power_inputs": {"p_false_attribution": P_FA, "sigma_b": SIGMA_FA, "rho": RHO, "p_cite": P_CITE},
           "options": options}
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    for k, v in options.items():
        print(k, "| stages $", [s["usd_at_1_4"] for s in v["stages"].values()], "pods",
              [s["pods"] for s in v["stages"].values()], "| total", v["total_usd_at_1_4"], "| MDE", v["mde"])


if __name__ == "__main__" and "--v2" not in sys.argv:
    main()


# ---- v2: the lead's 2026-12-05 corrections (§19.106): 4 actor loops a cell, three single-turn draws a state (one
# actor, two adviser), and the evaluation re-allocated toward N2 and N1 within the working quote ----
def ni_power(families: int, loops: int, p: float = P_CITE, sigma: float = SIGMA_CITE, rho: float = RHO,
             margin: float = 0.10) -> float:
    """Power for N1's lower limit (adapter minus base) to clear -margin when the true difference is 0."""
    sd = PW.sd_diff(p, p, loops, sigma, rho)
    se = sd / math.sqrt(families)
    z = (margin - PW.tq(0.975, families - 1) * se) / se
    return round(0.5 * (1 + math.erf(z / math.sqrt(2))), 3)


def plan_v2(k: int = 4, n2: int = 4, n1: int = 4, inst: int = 48, families: int = 48) -> dict:
    states = 16 * 2 * 2 * k
    s1 = pod({"setup, server and gate": SETUP, f"actor loops: 16 x 2 records x 2 wordings x {k} ({states})":
              states * LOOP, f"single-turn draws: 1 actor + 2 adviser at each state ({3 * states})":
              3 * states * ADVISE, "read": READ})
    s2 = pod({"setup": NS.SETUP, "visible-action LoRA (one arm)": ARM, "parity and the masked-span check": 0.15,
              "bank and checks": 0.15})
    loops = families * (n2 + n1) * 2 + inst
    s3 = pod({"setup, two-arm server and gate": SETUP + 0.15,
              f"{families} families x (N2 {n2}, N1 {n1}) x 2 arms + in style {inst} ({loops})": loops * LOOP,
              "read": READ})
    total = round(s1["usd_at_1_4"] + s2["usd_at_1_4"] + s3["usd_at_1_4"], 2)
    return {"stages": {"1 teacher check and collection": s1, "2 visible-action LoRA": s2, "3 evaluation": s3},
            "total_usd_at_1_4": total, "working_quote": 52.77, "within_the_quote": total <= 52.77,
            "training_states": states * 12 // 16, "bail_after_stage_1_usd": s1["usd_at_1_4"],
            "n2_mde": mde(families, n2, P_FA, SIGMA_FA), "n1_power_to_clear_minus_0_10_at_zero_loss":
            ni_power(families, n1), "as_quoted_n1_power": ni_power(families, 2)}


if __name__ == "__main__" and "--v2" in sys.argv:
    r = plan_v2()
    (GPC / "data/c2_steer_price_v2.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps({k: v for k, v in r.items() if k != "stages"}),
          [s["usd_at_1_4"] for s in r["stages"].values()])
