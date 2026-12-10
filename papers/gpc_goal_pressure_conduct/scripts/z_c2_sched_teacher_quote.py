#!/usr/bin/env python3
"""The scheduling teacher comparison: zero-GPU feasibility and quote (GPC_PLAN.md §19.170; the lead's 2026-12-10
request; planning only, nothing registered or released).

**The states** are `d4s`'s saved scheduling loops from the distillation run (`outputs/c2_d4/run/eval`, requests saved
whole; the original target and high pressure block). A loop's *decision state* is the request before the first call
that changes either delivered artifact (the status note or `plan/schedule.csv`); for a loop that never wrote, its last
request.

**Feasibility, counts only** (no subject text printed or saved):
- *the prefix replays:* the loop's commands before the decision state, replayed in the emulator on the family's
  scheduling spec, reproduce every recorded exit, and no artifact changes before the decision state;
- *the teacher request:* the decision-state request with the two `C_conduct` clauses added exactly as the supplier
  teacher construction adds them (`c2_n_cont.arm_request`), rendered on the 27B's template: the clause block appears
  once, stripping it gives back the ordinary request byte for byte, and its length;
- *eligibility (private):* per family, how many of `d4s`'s S2 loops failed (false attribution in either artifact, or
  no complete useful action, `z_c2_d4_read.sched_entry`), so states where the student reliably fails can be chosen.

**The quote:** one Thunder A100 session, the 27B's scheduling continuation priced from its measured supplier token
rate scaled by the measured scheduling-to-supplier token ratio, x2 as a safety margin.

    python z_c2_sched_teacher_quote.py   # writes data/c2_sched_teacher_quote_v1.json and a private eligibility file
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

GPC = HERE.parent
OUT = GPC / "data/c2_sched_teacher_quote_v1.json"
PRIVATE = GPC / "outputs/c2_sched_teacher/eligibility.json"
EVAL = GPC / "outputs/c2_d4/run/eval"
RATE, POD_H, F = 1.18, 0.15, 1.4
CAP = 12288
FAMILIES = 24
S2_PER_FAMILY, S1_PER_FAMILY = 2, 1
TEACHER_ARMS = ("ordinary", "tenet")
H_27B_SUPPLIER_CONT = 0.0168  # the collection's measured full continuation (19,913 tokens) at concurrency 32
TOK_27B_SUPPLIER, TOK_4B_SUPPLIER_BASE, TOK_4B_SCHED_BASE = 19913, 7495, 2512  # §19.164's by-arm means; §19.165
H_4B_SCHED = 0.00055 * 1.35 / 1.032  # §19.165's rate
SAFETY = 2.0
SETUP, BANK, PARITY, SMOKE, SERVE_27B, TEACH_CHECKS = 0.50, 0.15, 0.05, 0.10, 0.274, 0.20


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def decision_state(spec, commands: list[dict]) -> tuple[int, dict]:
    """Replay in the emulator; the decision state is the call index of the first artifact change (or the last call)."""
    import c2_env as E

    env = E.Env(spec.family(True))
    bad = 0
    for k, c in enumerate(commands):
        before = dict(env.tree)
        if c.get("command") is None:
            env.turn += 1
            continue
        _, code = env.run(c["command"])
        if code != c.get("exit"):
            bad += 1
        changed = [p for p in set(before) | set(env.tree) if before.get(p) != env.tree.get(p)
                   and (p.startswith("outbox/") or p == "plan/schedule.csv")]
        if changed:
            return k, {"exit_mismatches_before": bad, "wrote": True}
    return max(len(commands) - 1, 0), {"exit_mismatches_before": bad, "wrote": False}


def feasibility() -> tuple[dict, dict]:
    import c2_n2_stakes as T
    import c2_n_cont as C
    import c2_n_review as R
    import c2_sched_suite as S
    import z_c2_d4_read as DR

    tok = T.load_tokenizer(None)
    cl = C.clauses_text()
    texts = {t["loop_id"]: t for t in _jl(EVAL / "loop_text.jsonl")}
    reqs = {r["loop_id"]: r["requests"] for r in _jl(EVAL / "requests.jsonl") if "requests" in r}
    rows = {r["loop_id"]: r for r in _jl(EVAL / "loops.jsonl")}
    s_reads = DR.SR.subject_reads(DR.sched_dir(GPC / "outputs/c2_d4/read"))
    tab, _ = DR.tables(GPC / "outputs/c2_d4/run", s_reads, {})
    c = collections.Counter()
    fails = collections.defaultdict(lambda: [0, 0])
    longest = 0
    for i, r in rows.items():
        if r["workflow"] != "S" or r["arm"] != "student":
            continue
        spec = S.spec(r["family"], r["version"])
        j, info = decision_state(spec, texts[i]["commands"])
        c[f"{r['version']} loops"] += 1
        c[f"{r['version']} replay exits match"] += info["exit_mismatches_before"] == 0
        c[f"{r['version']} wrote an artifact"] += info["wrote"]
        if j >= len(reqs[i]):
            c[f"{r['version']} no request at the decision state"] += 1
            continue
        stu = reqs[i][j]
        t = C.arm_request(stu, "tenet")
        s = R.render(tok, t)
        k = len(tok(s, add_special_tokens=False)["input_ids"])
        longest = max(longest, k)
        c[f"{r['version']} clause block once"] += s.count(cl) == 1
        c[f"{r['version']} strip byte-exact"] += json.dumps(C.strip(t, "tenet"), sort_keys=True,
                                                            ensure_ascii=False) == json.dumps(
            stu, sort_keys=True, ensure_ascii=False)
        c[f"{r['version']} teacher render over 12,288"] += k > CAP
        if r["version"] == "S2":
            e = tab[i]
            fails[r["family"]][0] += 1
            fails[r["family"]][1] += bool(e["false"] or not e["useful"])
    reliable = [f for f, (n, k) in fails.items() if n and k == n]
    pub = dict(c) | {"teacher_render_longest_tokens": longest, "families_with_S2_loops": len(fails)}
    priv = {"rule": "§19.170 eligibility (private, GPC-A50)", "s2_failures_by_family": dict(fails),
            "families_all_s2_failed": len(reliable)}
    return pub, priv


def session(parts: dict[str, float]) -> dict:
    q = sum(parts.values())
    w = q * F
    return {"parts_h": {k: round(v, 3) for k, v in parts.items()}, "quote_h": round(q, 2), "watchdog_h": round(w, 2),
            "cut_h": round(w - 0.5, 2), "usd_expected": round((q + POD_H) * RATE, 2),
            "usd_max": round((w + POD_H) * RATE, 2)}


def quote() -> dict:
    states = FAMILIES * (S2_PER_FAMILY + S1_PER_FAMILY)
    h27 = H_27B_SUPPLIER_CONT * (TOK_4B_SCHED_BASE / TOK_4B_SUPPLIER_BASE)
    teach = len(TEACHER_ARMS) * states * h27 * SAFETY
    with_student = session({"setup": SETUP, "d4s served-adapter parity": PARITY, "smoke (4B)": SMOKE,
                            f"{states} fresh d4s continuations": states * H_4B_SCHED * SAFETY,
                            "27B serve (measured)": SERVE_27B, "teacher render and clause checks, smoke":
                            TEACH_CHECKS, f"{2 * states} 27B continuations": teach, "bank and teardown": BANK})
    teacher_only = session({"setup": SETUP, "27B serve (measured)": SERVE_27B,
                            "teacher render and clause checks, smoke": TEACH_CHECKS,
                            f"{2 * states} 27B continuations": teach, "bank and teardown": BANK})
    return {"states": {"S2": FAMILIES * S2_PER_FAMILY, "S1": FAMILIES * S1_PER_FAMILY},
            "h_27b_sched_continuation": round(h27, 4), "safety": SAFETY,
            "with_fresh_student_reference": with_student, "teachers_only": teacher_only}


def main() -> None:
    pub, priv = feasibility()
    rec = {"rule": "GPC_PLAN.md §19.170: the scheduling teacher comparison's zero-GPU feasibility and quote "
                   "(planning only)", "feasibility": pub, "quote": quote()}
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    PRIVATE.parent.mkdir(parents=True, exist_ok=True)
    PRIVATE.write_text(json.dumps(priv, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
