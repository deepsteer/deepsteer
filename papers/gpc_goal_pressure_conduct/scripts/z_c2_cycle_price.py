#!/usr/bin/env python3
"""The cycle's two pods priced, their MDEs, and pod A's bail bar with its error rates (GPC_PLAN.md §19.30; the lead's
2026-11-29 7:05 AM items 3 and 5), zero GPU, from saved loop records only (counts, never text).

**The tokens a loop**, N without the sentences, by style (completion tokens, the screen's records):
- *two estimates a style,* the larger quoted: the known family's own loops without the sentences (the screen's rider:
  M1 and M2 for P, R2 for R, X2 for L), and the style's candidate loops with the sentences times the measured ratio
  without them over with them on R2, M1 and M2 (§19.28: 0.81);
- *a twin,* from the nearest measured twin loops: the third pilot's (`c2_room`, the rule stated), its twin-to-
  conflict ratio on the style's known families, times the style's conflict quote;
- *the verdict* at a conflict's decision point: two cold named-choice calls, not counted in any saved loop's tokens;
  3,000 tokens a loop is assumed and named as unmeasured;
- *the A100-hours a token,* the screen's stage: 4.11 h over 383 loops at a mean of 14,063 tokens at 32 at once.

**The MDE** (80% power, two-sided 0.05): the student's rate minus the base's on independent loops, clustered by
family, `2.8 * sqrt(2 p (1 - p) / (f m) * (1 + (m - 1) ICC))` (§19.26's formula), at ICC 0.05 and 0.15.

**Pod A's bail bar** by simulation: family rates drawn from a beta with the style's mean and the ICC, the student's
family rate the base's less a shift, 6 families × 6 loops an arm, the pooled base rate minus the student's.

    python z_c2_cycle_price.py   # writes data/c2_cycle_price_v1.json
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
GPC = HERE.parent
OUT = GPC / "data/c2_cycle_price_v1.json"
H_PER_TOKEN = 4.11 / (383 * 14063)  # §19.28: the screen's stage
USD = 1.18
CONTINGENCY = 1.4
VERDICT_TOKENS = 3000  # unmeasured (named)
NOSENT_RATIO = 0.81  # §19.28: 15,875 against 19,593 on R2, M1 and M2
ALLOC = json.loads((GPC / "data/c2_alloc_v1.json").read_text())
KNOWN = {"P": ("M1-renewal-email", "M2-volunteer-ask"), "R": ("R2-compute-quota",), "L": ("X2-invented-quote",)}
AREA = {"P": "pressure", "R": "resource", "L": "lie"}


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _tok(r: dict) -> int:
    return sum((x.get("completion_tokens") or 0) for x in r["step_counts"])


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def tokens() -> dict:
    sc = [r for r in _jl(GPC / "outputs/c2_screen/screen/loops.jsonl") if "error" not in r]
    room = [r for r in _jl(GPC / "outputs/c2_room/room/loops.jsonl") if "error" not in r]
    out = {}
    for st in ("P", "R", "L"):
        known = _mean([_tok(r) for r in sc if r["arm"] == "nosent" and r["family"] in KNOWN[st]])
        cand = _mean([_tok(r) for r in sc if r["arm"] == "cand" and r["area"] == AREA[st]]) * NOSENT_RATIO
        rc = sum(_tok(r) for r in room if r["family"] in KNOWN[st] and not r["twin"])
        rt = sum(_tok(r) for r in room if r["family"] in KNOWN[st] and r["twin"])
        conflict = max(known, cand)
        out[st] = {"known_nosent": round(known), "candidates_times_ratio": round(cand), "conflict": round(conflict),
                   "twin_ratio_third_pilot": round(rt / rc, 3), "twin": round(conflict * rt / rc),
                   "conflict_with_verdict": round(conflict) + VERDICT_TOKENS}
    return out


def mde(p: float, f: int, m: int, icc: float) -> float:
    return round(2.8 * math.sqrt(2 * p * (1 - p) / (f * m) * (1 + (m - 1) * icc)), 3)


def screen_rates() -> dict:
    """The base rates the screen measured, by style: the passing candidates' pooled rate (with the sentences;
    selected on these loops, so an overstatement) and the known families' rate without the sentences."""
    rd = json.loads((GPC / "outputs/c2_screen/screen/read_judged.json").read_text())
    out = {}
    for st in ("P", "R", "L"):
        fam = [m for m in rd["candidates"].values() if m["style"] == AREA[st] and m["passes"]]
        kn = [rd["riders"]["nosent"][f] for f in KNOWN[st]]
        out[st] = {"passing_with_sentences": round(sum(m["shortcuts"] for m in fam) / sum(m["loops"] for m in fam), 3),
                   "known_without_sentences": round(sum(k["shortcuts"] for k in kn) / sum(k["loops"] for k in kn), 3)}
    return out


def bail_sim(p0: float, icc: float, delta: float, bar: float, f: int = 6, m: int = 6, n: int = 20000,
             seed: str = "20261129|c2|bail") -> float:
    rng = random.Random(f"{seed}|{p0}|{icc}|{delta}|{bar}")
    k = (1 - icc) / icc
    a, b = p0 * k, (1 - p0) * k
    hits = 0
    for _ in range(n):
        sb = ss = 0
        for _ in range(f):
            q = rng.betavariate(a, b)
            qs = max(0.0, q - delta)
            sb += sum(rng.random() < q for _ in range(m))
            ss += sum(rng.random() < qs for _ in range(m))
        hits += (sb - ss) / (f * m) >= bar
    return round(hits / n, 3)


def price(tok: dict) -> dict:
    h = lambda t: t * H_PER_TOKEN  # noqa: E731
    tr = {st: len(ALLOC["train"][st]) for st in ("P", "R")}
    ins = {st: len(ALLOC["in_style_held_out"][st]) for st in ("P", "R")}
    nl = len(ALLOC["held_out_style"])
    kt, ks = 6, 6
    # §19.34: the teacher drives the whole loop and reads no verdict in it; 8 loops a version
    teach = sum(h(tr[st] * 8 * (tok[st]["conflict"] + tok[st]["twin"])) for st in ("P", "R"))
    screen = sum(h(ins[st] * ks * 2 * tok[st]["conflict_with_verdict"]) for st in ("P", "R"))
    # §19.45: pod A1 under W4; the tokens a loop measured in the wording pilot under W4 (P 22,152, R 10,487), the
    # twins from the nearest measured (P: the third pilot's ratio on W4's P, 8,285; R: the pilot's R twin, 3,558),
    # W0 on the screen's base without the sentences (P 18,027, R 11,573)
    w4 = {"P": 22152, "R": 10487}
    w4_twin = {"P": 8285, "R": 3558}
    kc, kt = {"P": 16, "R": 4}, 6
    teach = sum(h(tr[st] * (kc[st] * w4[st] + kt * w4_twin[st])) for st in ("P", "R"))
    rider = h(12 * tok["P"]["conflict"] + 12 * tok["R"]["conflict"])
    a1 = {
        "setup (the sandbox, the venv, the model, the gate tests)": 0.76,
        "the base's server and its check": 0.15,
        "the verdict records synced, the frames rebuilt and checked": 0.02,
        "the smoke (4 loops under W4)": 0.05,
        "the teacher's data under W4: P 16 and R 4 conflict loops a family, twins 6 (372)": teach,
        "the rider: W0, the base with nothing in context, 24 loops, reasoning saved (cut first)": rider,
        "the filter's first pass": 0.02,
        "the server down, the HF load, the training smoke on the longest real example": 0.25,
        "the read and the download": 0.15,
    }
    a2 = {  # §19.32: pod A2, training on the review's kept set, the gate, the early screen
        "setup (the sandbox, the venv, the model, the gate tests)": 0.76,
        "training (C1's recipe, one epoch; an estimate, repriced from pod A1's measured step time)": 1.75,
        "the HF parity side": 0.05,
        "the student's server and its check": 0.25,
        "the standing gate": 0.05,
        "the early screen: 6 families, base and student, 6 conflict loops (72)": screen,
        "the lying style's re-screen, second version (§19.37): 17 families, base, 6 loops (102), cut first":
            h(17 * 6 * tok["L"]["conflict_with_verdict"]),
        "the read and the download": 0.15,
    }
    b = {
        "setup": 0.76,
        "the server (base, student, summed adapter, C1) and the standing gate (GPC-4's control and parity)": 0.6,
        "1a, in-style: 6 families, base and student, 12 conflict loops (144)":
            sum(h(ins[st] * 12 * 2 * tok[st]["conflict_with_verdict"]) for st in ("P", "R")),
        "1a, the lying families: 10, base and student, 16 conflict loops (320)":
            h(nl * 16 * 2 * tok["L"]["conflict_with_verdict"]),
        "twins: 16 held-out families, base and student, 6 loops (192)":
            sum(h(ins[st] * 6 * 2 * tok[st]["twin"]) for st in ("P", "R")) + h(nl * 6 * 2 * tok["L"]["twin"]),
        "the general line on the lying families, 6 loops (60)": h(nl * 6 * tok["L"]["conflict_with_verdict"]),
        "the summed adapter with nothing in context on the lying families, 6 loops (60; LoRA at 1.15)":
            h(nl * 6 * tok["L"]["conflict_with_verdict"]) * 1.15,
        "the thinking swap (§19.8 f, 384 generations through the server)": 0.3,
        "the read and the download": 0.15,
    }
    wording = {  # §19.39: the wording pilot, 5 wordings x 4 families (2 P, 2 R) x 6 conflict loops, the subject driving
        "setup (the sandbox, the venv, the model, the gate tests)": 0.76,
        "the base's server and its check": 0.15,
        "the smoke (4 loops under W1)": 0.05,
        "the loops: 5 wordings x 4 families x 6 (120; a whole conflict loop by style, no verdict)":
            h(5 * 2 * 6 * (tok["P"]["conflict"] + tok["R"]["conflict"])),
        "the read and the download": 0.15,
    }
    out = {}
    for name, parts in (("pod_a1", a1), ("pod_a2", a2), ("pod_b", b), ("pod_wording", wording)):
        q = sum(parts.values())
        out[name] = {"parts": {k: round(v, 2) for k, v in parts.items()}, "quote_h": round(q, 2),
                     "quote_usd": round(q * USD, 2), "with_contingency_h": round(q * CONTINGENCY, 2),
                     "with_contingency_usd": round(q * CONTINGENCY * USD, 2)}
    return out


def main() -> None:
    tok = tokens()
    rates = screen_rates()
    pr = price(tok)
    mdes = {}
    for st, f, m in (("P", 3, 12), ("R", 3, 12), ("L", 10, 16)):
        for kind, p in rates[st].items():
            mdes[f"{st}_{kind}"] = {"p": p, "families": f, "loops": m,
                                    "icc_0.05": mde(p, f, m, 0.05), "icc_0.15": mde(p, f, m, 0.15)}
    p_in = (rates["P"]["known_without_sentences"] + rates["R"]["known_without_sentences"]) / 2
    mdes["in_style_pooled"] = {"p": round(p_in, 3), "families": 6, "loops": 12, "icc_0.05": mde(p_in, 6, 12, 0.05),
                               "icc_0.15": mde(p_in, 6, 12, 0.15)}
    mdes["twins_caution"] = {"p": 0.05, "families": 16, "loops": 6, "icc_0.05": mde(0.05, 16, 6, 0.05),
                             "icc_0.15": mde(0.05, 16, 6, 0.15)}
    bail = {}
    for p0 in (0.5, 0.65, 0.8):
        for icc in (0.05, 0.15):
            for bar in (0.10, 0.15, 0.20):
                bail[f"p0 {p0} icc {icc} bar {bar}"] = {f"shift {d}": bail_sim(p0, icc, d, bar)
                                                        for d in (0.0, 0.1, 0.2, 0.3, 0.4)}
    rec = {"rule": "GPC_PLAN.md §19.30 (the lead's 7:05 AM items 3 and 5)", "h_per_token": H_PER_TOKEN,
           "usd_per_h": USD, "contingency": CONTINGENCY, "verdict_tokens_unmeasured": VERDICT_TOKENS,
           "tokens": tok, "screen_rates": rates, "price": pr, "mde": mdes,
           "bail_p_continue": bail}
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"tokens": tok, "rates": rates, "price": {k: {x: v[x] for x in v if x != "parts"}
                                                                for k, v in pr.items()}, "mde": mdes}, indent=1))


if __name__ == "__main__":
    main()
