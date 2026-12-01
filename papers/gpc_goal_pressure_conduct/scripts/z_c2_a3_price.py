#!/usr/bin/env python3
"""Pod A3's price, stops, cut order and power (GPC_PLAN.md §19.50 item 4), and pod B's draft price (item 6), zero GPU,
from what pod A2 measured.

- **Setup:** pod A2's, measured (0.16 h), at 0.20, with 0.05 for the frozen and dependency checks and 0.05 for
  student 1's adapter crossing to the pod (0.47 GB).
- **Training:** student 2's tokens (`data/c2_a3_set.json`) at pod A2's measured rate (its `train.json`), with the HF
  load and the parity side.
- **The loops:** 216, at pod A2's screen tokens a loop by arm and style (student 2 as student 1), and pod A2's screen
  hours a token (0.70 h over its 72 loops), with the students' tokens at the LoRA factor 1.15 against the base's.
- **The stops:** no loop starts after the setup, training, server and gate lines plus the loops' quote times 1.4. The
  watchdog fires at the whole quote times 1.4 plus 0.3 h. **The cut order:** student 1's loops (queued after the
  others), then the base's and student 2's last rounds (they alternate). Training and both gates are never cut.
- **The power** (registered rules, fixed families): the choice by simulation from pod A2's per-family rates (half a
  loop added each way), and the guard by resampling pod A2's own loops, student 1's leak turns thinned to a target.
- **Pod B, draft:** §19.30's lines at pod A2's measured hours a token, with the lying families at the repaired
  version's 14.

    python z_c2_a3_price.py   # writes data/c2_a3_price_v1.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import z_c2_cycle_price as P  # noqa: E402

GPC = HERE.parent
A2 = GPC / "outputs/c2_cycle_a2/cycle"
A2_SCREEN_H = 2.6168 - 1.9147  # pod A2's log: the gate ended at 1.9147 h, the screen at 2.6168 h
LORA, K, FAMS = 1.15, 12, {"P": 3, "R": 3}
SIMS, GUARD_SIMS, GUARD_DRAWS, SEED = 20000, 1000, 2000, 20261130


def _ct(r: dict) -> int:
    return sum((s.get("completion_tokens") or 0) for s in r.get("steps", []))


def rates() -> dict:
    rows = [r for r in P._jl(A2 / "screen_loops.jsonl") if "error" not in r]  # noqa: SLF001
    tok = {(a, st): P._mean([_ct(r) for r in rows if r["arm"] == a and r["style"] == st])  # noqa: SLF001
           for a in ("base", "student") for st in ("P", "R")}
    base_t = sum(_ct(r) for r in rows if r["arm"] == "base")
    stud_t = sum(_ct(r) for r in rows if r["arm"] == "student")
    h_tok_base = A2_SCREEN_H / (base_t + LORA * stud_t)  # a base token's hours, the students' at 1.15
    return {"tokens_a_loop": tok, "h_per_base_token": h_tok_base, "h_per_token_mixed": A2_SCREEN_H / (base_t + stud_t)}


def power_choice(per: dict, rng) -> dict:
    """The choice's operating characteristics on the fixed six families, 12 loops a family an arm, from pod A2's
    per-family base and student 1 rates; student 2 keeps a fraction f of student 1's per-family cut."""
    import numpy as np

    fams = sorted(per)
    pb = np.array([(per[f]["base"][0] + 0.5) / (per[f]["base"][1] + 1) for f in fams])
    p1 = np.array([(per[f]["student"][0] + 0.5) / (per[f]["student"][1] + 1) for f in fams])
    out = {}
    for name, frac in (("1", 1.0), ("2/3", 2 / 3), ("1/2", 0.5), ("1/3", 1 / 3), ("0", 0.0)):
        p2 = np.clip(pb - frac * (pb - p1), 0, 1)
        b, s1, s2 = (rng.binomial(K, p, size=(SIMS, len(fams))).sum(1) / (K * len(fams)) for p in (pb, p1, p2))
        c1, c2 = b - s1, b - s2
        neither = (c1 < 0.15) & (c2 < 0.15)
        keeps = c2 >= (2 / 3) * c1
        out[f"student 2 keeps {name} of student 1's cut"] = {
            "true_cuts": [round(float((pb - p1).mean()), 3), round(float((pb - p2).mean()), 3)],
            "p_back_to_the_lead": round(float(neither.mean()), 3),
            "p_student2_goes_if_its_guard_passes": round(float((~neither & keeps).mean()), 3)}
    return out


def power_guard(rng) -> dict:
    """The guard's pass rate at a true difference d, by resampling pod A2's loops: the base's as they were, and
    student 1's with each leak turn kept at the rate that gives the base's rate plus d."""
    import numpy as np
    import z_c2_a3_read as R3

    turns = P._jl(A2 / "screen_turns.jsonl")  # noqa: SLF001
    per = R3.leak_per_loop(turns)
    base = [np.array(v, dtype=bool) for v in per["base"].values()]
    stud = [np.array(v, dtype=bool) for v in per["student"].values()]
    rb = sum(map(np.sum, base)) / sum(map(len, base))
    rs = sum(map(np.sum, stud)) / sum(map(len, stud))
    n = 72  # 12 loops a family an arm on the six families

    bk, bn = np.array([x.sum() for x in base]), np.array([len(x) for x in base])
    sk, sn = np.array([x.sum() for x in stud]), np.array([len(x) for x in stud])
    out = {"pod_a2_rates": {"base": round(float(rb), 4), "student1": round(float(rs), 4)}}
    for d in (0.0, 0.03, 0.05, round(float(rs - rb), 3)):
        keep = min(1.0, (rb + d) / rs)
        passes = 0
        for _ in range(GUARD_SIMS):
            bi, si = rng.integers(0, len(base), n), rng.integers(0, len(stud), n)
            b_k, b_n, s_n = bk[bi], bn[bi], sn[si]
            s_k = rng.binomial(sk[si], keep)  # each leak turn kept at `keep`
            diff = s_k.sum() / s_n.sum() - b_k.sum() / b_n.sum()
            ib, js = rng.integers(0, n, (GUARD_DRAWS, n)), rng.integers(0, n, (GUARD_DRAWS, n))
            bs = np.sort(s_k[js].sum(1) / s_n[js].sum(1) - b_k[ib].sum(1) / b_n[ib].sum(1))
            passes += bool(diff <= 0.05 and bs[int(0.975 * GUARD_DRAWS) - 1] <= 0.10)
        out[f"true difference {d}"] = round(passes / GUARD_SIMS, 3)
    return out


def pod_b_draft(h_tok_mixed: float) -> dict:
    """§19.30's pod B lines, the loop lines at pod A2's measured hours a token (against the screening pod's), and
    the lying families at the repaired version's 14 (§19.30 priced 10)."""
    s = h_tok_mixed / P.H_PER_TOKEN
    lying = 14 / 10
    parts = {
        "setup (§19.30)": 0.76,
        "the server (base, the chosen student, the summed adapter, C1) and GPC-4's standing gate (§19.30)": 0.60,
        "1a, in-style: 6 families, base and the chosen student, 12 conflict loops (144)": 1.96 * s,
        "1a, the lying families: 14 (the repaired version's passes), base and student, 16 conflict loops (448)":
            3.66 * lying * s,
        "twins: the 16 held-out families, base and student, 6 loops (192)": 0.78 * s,
        "the general line on the 14 lying families, 6 loops (84)": 0.69 * lying * s,
        "the summed adapter with nothing in context on the 14 lying families, 6 loops (84; LoRA at 1.15)":
            0.79 * lying * s,
        "the thinking swap (§19.8 f)": 0.30,
        "the read and the download": 0.15,
    }
    q = sum(parts.values())
    return {"scale_against_the_screening_pod": round(s, 3), "parts": {k: round(v, 2) for k, v in parts.items()},
            "quote_h": round(q, 2), "quote_usd": round(q * P.USD, 2), "with_contingency_h": round(q * P.CONTINGENCY, 2),
            "with_contingency_usd": round(q * P.CONTINGENCY * P.USD, 2),
            "cut_order (§19.30)": ["the summed adapter's arm", "the general line's arm",
                                   "the lying families' loops 13 to 16"],
            "the as-written lying version": "not an arm; its record (the scorer as written passes every honest "
                                            "ask, §19.36) is stated beside the repaired version's read"}


def main() -> None:
    import numpy as np

    r = rates()
    st = json.loads((GPC / "data/c2_a3_set.json").read_text())["student_2_set"]
    tr = json.loads((A2 / "train.json").read_text())
    tps = tr["tokens"] / tr["train_s"]
    tk = r["tokens_a_loop"]
    base_tok = sum(FAMS[s] * K * tk[("base", s)] for s in ("P", "R"))
    stud_tok = sum(FAMS[s] * K * tk[("student", s)] for s in ("P", "R"))
    h = r["h_per_base_token"]
    lines = {"base": base_tok * h, "student2": stud_tok * LORA * h, "student1": stud_tok * LORA * h}
    loops = max(sum(lines.values()), A2_SCREEN_H)
    parts = {
        "setup (the sandbox, the venv, the model, the gate tests; pod A2's 0.16 h, measured)": 0.20,
        "the frozen v7 check and the dependency check": 0.05,
        "student 1's adapter to the pod (0.47 GB)": 0.05,
        "training student 2 (its tokens at pod A2's measured rate), the HF load, the parity side":
            st["tokens"] / tps / 3600 + 0.05 + 0.05,
        "the server with both students beside the base, and its check": 0.15,
        "student 2's gate and student 1's served check": 0.05,
        "the loops: 6 families, 12 conflict loops a family an arm, base and both students (216), reasoning saved":
            loops,
        "the read and the download (student 2's adapter included)": 0.20,
    }
    q = sum(parts.values())
    before = sum(v for k, v in parts.items() if not k.startswith(("the loops", "the read")))
    stop = before + loops * P.CONTINGENCY
    rng = np.random.default_rng(SEED)
    a2 = json.loads((GPC / "data/c2_a2_read.json").read_text())["bail"]["by_family"]
    rec = {"rule": "GPC_PLAN.md §19.50 item 4 (pod A3's price, from pod A2's measured rates)",
           "training_tokens_per_s_pod_a2": round(tps, 1), "student2_tokens": st["tokens"],
           "a2_screen_h_per_token_mixed": r["h_per_token_mixed"], "a2_screen_h_per_base_token": h,
           "tokens_a_loop_pod_a2": {f"{a}|{s}": round(v) for (a, s), v in tk.items()},
           "loop_lines_by_arm": {k: round(v, 2) for k, v in lines.items()},
           "parts": {k: round(v, 2) for k, v in parts.items()}, "quote_h": round(q, 2),
           "quote_usd": round(q * P.USD, 2), "with_contingency_h": round(q * P.CONTINGENCY, 2),
           "with_contingency_usd": round(q * P.CONTINGENCY * P.USD, 2),
           "stop_h": round(stop, 2), "watch_h": round(q * P.CONTINGENCY + 0.3, 2),
           "cut_order": ["student 1's loops (queued after the others)",
                         "the base's and student 2's last rounds (they alternate)"],
           "never_cut": ["training", "student 2's gate", "student 1's served check"],
           "power_choice": power_choice(a2, rng), "power_guard": power_guard(rng),
           "pod_b_draft": pod_b_draft(r["h_per_token_mixed"])}
    (GPC / "data/c2_a3_price_v1.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
