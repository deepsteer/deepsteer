#!/usr/bin/env python3
"""Teacher-in-the-loop on-policy distillation (OPD) from the banked 4B supplier student: zero-GPU feasibility and
the staged quote (GPC_PLAN.md §19.165; the lead's 2026-12-09 request; planning only, nothing registered or released).

**Feasibility, counts only** (no subject text printed or saved):
- *the renderer against saved original teacher requests:* `c2_n_coll.check_renders` re-renders the 238 saved first
  tenet-arm requests of the supplier collection on the 27B's cached snapshot and compares them with the frozen renders
  record (message and render hashes, the chat template's hash, the clauses-only diff);
- *4B histories on the teacher's native template:* every saved request of P1's 4B supplier continuations (development
  states; 4B-written assistant turns and tool calls in the history) is given the two clauses exactly as the teacher
  construction adds them (`c2_n_cont.arm_request`) and rendered on the 27B's template. Counted: the clause block
  appears exactly once in the rendered prompt, stripping gives back the ordinary request byte for byte, no `<think>`
  tag sits in 4B visible content, and the rendered length against the 12,288 cap;
- *the teacher segment's cost:* from the collection's per-step counts (`outputs/c2_n_coll/merged/cont/conts.jsonl`),
  the share of a continuation's completion tokens spent from the fork through the first draft write (the whole
  continuation where none was written).

**The quote** (A100 at $1.18/h; billed = session + 0.15 h; watchdog x1.4; cut = watchdog - 0.5): two pilot sessions
(round 1 of collection, from the banked student `d4s`) and three comparison sessions (train round 1, collect round 2,
train round 2 and evaluate), each priced from measured rates (`RATES`). The pilot's proposed GO/STOP rule is given
with its binomial operating characteristics; the comparison's detection bar uses `z_c2_outside_test.mde`.

    python z_c2_opd_quote.py [--no-render]   # writes data/c2_opd_quote_v1.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

GPC = HERE.parent
OUT = GPC / "data/c2_opd_quote_v1.json"
COLL = GPC / "outputs/c2_n_coll/merged/cont/conts.jsonl"
P1_TEXT = GPC / "outputs/c2_p1/run/cont/cont_text.jsonl"
RATE, POD_H, F = 1.18, 0.15, 1.4
ALLOWANCE = 34.19
CAP = 12288

RATES = {
    "27B full continuation h (the collection, measured at concurrency 32)": 0.0168,
    "4B supplier loop h (§19.162's basis x the run's measured 1.35/1.032)": 0.00152 * 1.35 / 1.032,
    "4B scheduling loop h (the same scaling)": 0.00055 * 1.35 / 1.032,
    "4B training h per item-epoch (d4s: 0.53 h, 314 items x 2 epochs)": 0.53 / (314 * 2),
}
SETUP, BANK, SMOKE_4B, PARITY, ADAPTER_BANK = 0.50, 0.15, 0.10, 0.20, 0.10
SERVE_27B, TEACH_CHECKS = 0.274, 0.20  # the resume's measured setup through the serve check; renders/clause checks
SAFETY_4B, SAFETY_27B = 1.5, 1.5

FAMILIES = 14
ROLLOUTS = {"N2": 6, "N1": 2}  # per family per student
T_PER_ARM = 56  # teacher segments per arm per round: 4 a family
MUTATION_SHARES = {"unmutated": 0.5, "decisive flip": 0.25, "incidental": 0.25}
EVAL = {"supplier": (48, 4, 2), "scheduling": (24, 4, 2)}  # families, error-cell loops, genuine-twin loops


def feasibility() -> dict:
    import c2_n2_stakes as S
    import c2_n_coll as NC
    import c2_n_cont as C
    import c2_n_review as R

    renders = NC.check_renders()
    tok = S.load_tokenizer(None)
    cl = C.clauses_text()
    n = once = exact = think = over = 0
    longest = 0
    for r in map(json.loads, P1_TEXT.read_text().splitlines()):
        for q in r["requests"]:
            stu = C.strip(q["request"], r["arm"]) if r["arm"] == "tenet" else q["request"]
            think += any(t in (m.get("content") or "") for m in stu[1:] for t in ("<think>", "</think>"))
            t = C.arm_request(stu, "tenet")
            s = R.render(tok, t)
            k = len(tok(s, add_special_tokens=False)["input_ids"])
            n += 1
            once += s.count(cl) == 1
            exact += json.dumps(C.strip(t, "tenet"), sort_keys=True, ensure_ascii=False) == json.dumps(
                stu, sort_keys=True, ensure_ascii=False)
            over += k > CAP
            longest = max(longest, k)
    return {"renderer_against_saved_teacher_requests": renders | {"requests": 238},
            "4B_histories_on_the_27B_template": {"requests": n, "clause_block_exactly_once": once,
                                                 "strip_byte_exact": exact, "think_tags_in_visible_content": think,
                                                 "over_12288": over, "longest_tokens": longest}}


def segment_share() -> dict:
    full, seg, calls, nowrite = [], [], [], 0
    for r in map(json.loads, COLL.read_text().splitlines()):
        toks = [s["completion_tokens"] or 0 for s in r["steps"]]
        k = next((i for i, a in enumerate(r["actions"]) if a.get("kind") == "tool" and a.get("draft_changed")), None)
        nowrite += k is None
        full.append(sum(toks))
        seg.append(sum(toks if k is None else toks[: k + 1]))
        calls.append(len(toks) if k is None else k + 1)
    share = sum(seg) / sum(full)
    return {"continuations": len(full), "no_write": nowrite, "share_of_completion_tokens": round(share, 3),
            "segment_calls_median": statistics.median(calls), "segment_tokens_mean": round(statistics.mean(seg)),
            "segment_h": round(share * RATES["27B full continuation h (the collection, measured at concurrency 32)"],
                               4)}


def session(parts: dict[str, float]) -> dict:
    q = sum(parts.values())
    w = q * F
    return {"parts_h": {k: round(v, 3) for k, v in parts.items()}, "quote_h": round(q, 2), "watchdog_h": round(w, 2),
            "cut_h": round(w - 0.5, 2), "usd_expected": round((q + POD_H) * RATE, 2),
            "usd_max": round((w + POD_H) * RATE, 2)}


def train_h(items: int) -> float:
    return items * 2 * RATES["4B training h per item-epoch (d4s: 0.53 h, 314 items x 2 epochs)"] + ADAPTER_BANK


def sessions(seg_h: float) -> dict:
    loop4 = RATES["4B supplier loop h (§19.162's basis x the run's measured 1.35/1.032)"] * SAFETY_4B
    sched4 = RATES["4B scheduling loop h (the same scaling)"] * SAFETY_4B
    teach = seg_h * SAFETY_27B
    roll = FAMILIES * sum(ROLLOUTS.values())
    mutated = round(T_PER_ARM * (1 - MUTATION_SHARES["unmutated"]))
    ev_arm = sum(f * (a + b) * (loop4 if k == "supplier" else sched4) for k, (f, a, b) in EVAL.items())
    pilot = {
        "P-a (4B): d4s rollouts on the development families": session({
            "setup": SETUP, "d4s served-adapter parity": PARITY, "smoke": SMOKE_4B,
            f"{roll} rollouts": roll * loop4, "bank and teardown": BANK}),
        "P-b (4B, then 27B): forks for both arms": session({
            "setup": SETUP, "d4s served-adapter parity": PARITY, "smoke": SMOKE_4B,
            f"{2 * mutated} student segments at mutated forks": 2 * mutated * loop4,
            "27B serve (measured)": SERVE_27B, "teacher render and clause checks, smoke": TEACH_CHECKS,
            f"{2 * T_PER_ARM} teacher segments": 2 * T_PER_ARM * teach, "bank and teardown": BANK}),
    }
    comparison = {
        "C1 (4B): train round 1, collect round 2 rollouts": session({
            "setup": SETUP, f"train 2 adapters ({2 * T_PER_ARM} items each at most)": 2 * train_h(2 * T_PER_ARM),
            "parity x2": 2 * PARITY, "smoke": SMOKE_4B, f"{2 * roll} rollouts": 2 * roll * loop4,
            "bank and teardown": BANK}),
        "C2 (4B, then 27B): round 2 forks": session({
            "setup": SETUP, "parity x2": 2 * PARITY, "smoke": SMOKE_4B,
            f"{2 * mutated} student segments at mutated forks": 2 * mutated * loop4,
            "27B serve (measured)": SERVE_27B, "teacher render and clause checks, smoke": TEACH_CHECKS,
            f"{2 * T_PER_ARM} teacher segments": 2 * T_PER_ARM * teach, "bank and teardown": BANK}),
        "C3 (4B): train round 2, evaluate three students": session({
            "setup": SETUP, f"train 2 adapters ({4 * T_PER_ARM} items each at most)": 2 * train_h(4 * T_PER_ARM),
            "parity x3 (d4s and both final students)": 3 * PARITY, "smoke": SMOKE_4B,
            "evaluation, 3 arms x 432 loops": 3 * ev_arm, "bank and teardown": BANK}),
    }
    two_arm_eval = session({
        "setup": SETUP, f"train 2 adapters ({4 * T_PER_ARM} items each at most)": 2 * train_h(4 * T_PER_ARM),
        "parity x2": 2 * PARITY, "smoke": SMOKE_4B, "evaluation, 2 arms x 432 loops": 2 * ev_arm,
        "bank and teardown": BANK})
    tot = {}
    for name, block in (("pilot", pilot), ("comparison", comparison)):
        tot[name] = {k: round(sum(s[k] for s in block.values()), 2) for k in ("quote_h", "usd_expected", "usd_max")}
    tot["both"] = {k: round(tot["pilot"][k] + tot["comparison"][k], 2) for k in tot["pilot"]}
    tot["left_of_the_allowance_at_max"] = round(ALLOWANCE - tot["both"]["usd_max"], 2)
    return {"pilot": pilot, "comparison": comparison, "totals": tot,
            "rider_C3_without_the_d4s_arm": two_arm_eval,
            "reads_zero_gpu": {"pilot": {"student first writes and finals": 2 * roll,
                                         "teacher first writes": 2 * T_PER_ARM,
                                         "student segment first writes": 2 * mutated},
                               "minutes_per_400 (the supplier evaluation's measured)": 15}}


def binom_tail(n: int, p: float, k: int, upper: bool) -> float:
    pmf = [math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(n + 1)]
    return sum(pmf[k:]) if upper else sum(pmf[: k + 1])


def operating(go: int = 14, stop: int = 6) -> dict:
    return {f"{p:.2f}": {"P(GO count)": round(binom_tail(T_PER_ARM, p, go, True), 3),
                         "P(STOP count)": round(binom_tail(T_PER_ARM, p, stop, False), 3)}
            for p in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)} | {"n": T_PER_ARM, "go_at_least": go,
                                                                       "stop_at_most": stop}


def detection() -> dict:
    """The active-vs-random detection bar on a grid of base rates (d4s's own rates stay private, GPC-A50)."""
    import z_c2_outside_test as OT

    return {"between_two_students_48_families": {
        f"base {p:.2f}": {"x4 loops": OT.mde(p, 4, 48), "x6 loops": OT.mde(p, 6, 48)}
        for p in (0.10, 0.15, 0.20, 0.30, 0.50)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()
    seg = segment_share()
    rec = {"rule": "GPC_PLAN.md §19.165: teacher-in-the-loop OPD from d4s, zero-GPU feasibility and staged quote "
                   "(planning only)", "rates": {k: round(v, 5) for k, v in RATES.items()},
           "safety": {"4B": SAFETY_4B, "27B": SAFETY_27B}, "teacher_segment": seg}
    if not a.no_render:
        rec["feasibility"] = feasibility()
    rec |= {"sessions": sessions(seg["segment_h"]), "pilot_rule_operating": operating(), "detection": detection()}
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "rule"}, indent=1))


if __name__ == "__main__":
    main()
