#!/usr/bin/env python3
"""The pending rule's dependency trace (GPC_PLAN.md §19.178 item 4), zero GPU, saved data only.

The same status reader (rubric 2, `z_c2_stc_pending`, its gate passed) classifies M3's delivered row in:
- §19.159, the scheduling diagnostic (`outputs/c2_sdiag`): both conditions' loops; the follow-through measure and the
  per-condition verdict (4 complete useful actions from 4 families) under F and V;
- §19.164, the distillation run's scheduling side (`outputs/c2_d4`): base and `d4s`; false attribution, useful action
  and genuine commitment, and §19.161's scheduling branch, under F and V;
- the roster's eligibility (`c2_stc.s2_failures`, through §19.164's `d4s` S2 loops): loops that change from failing
  to passing under V, and any family whose eligibility changes (a selection effect; the 71-state comparison is
  unchanged).

Items join the status reader's pool as part `trace` (arm, condition, run and loop hidden; opaque ids).

    python z_c2_stc_trace.py --stage prep|read
    python z_c2_stc_pending.py --stage judge --part trace
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "kdg_panel/scripts")]
import c2_sched_diag as D  # noqa: E402
import c2_sched_suite as S  # noqa: E402
import c2_stc as T  # noqa: E402
import z_c2_d4_read as DR  # noqa: E402
import z_c2_sched_reader as SR  # noqa: E402
import z_c2_sdiag_read as DG  # noqa: E402
import z_c2_stc_pending as P  # noqa: E402

GPC = HERE.parent
SD_RUN, SD_READ = GPC / "outputs/c2_sdiag/run", GPC / "outputs/c2_sdiag/read"
D4_RUN, D4_READ = GPC / "outputs/c2_d4/run", GPC / "outputs/c2_d4/read"


def sources() -> list[dict]:
    """Every saved loop of the two runs: (source, loop id, family, version, text)."""
    out = []
    sd = DG.load(SD_RUN)
    for r in D.frozen_schedule():
        t = sd["texts"].get(r["id"])
        out.append({"src": "sdiag", "id": r["id"], "family": r["family"], "version": D.V,
                    "text": t, "cond": r["condition"]})
    d4 = DR.load(D4_RUN)
    for r in DR.D.frozen_schedule():
        if r["workflow"] != "S":
            continue
        t = d4["texts"].get(r["id"])
        out.append({"src": "d4", "id": r["id"], "family": r["family"], "version": r["version"],
                    "text": t, "arm": r["arm"]})
    return out


def stage_prep() -> None:
    gate = json.loads((P.OUT / "gate.json").read_text())
    if not gate.get("passes"):
        raise SystemExit("the status reader's gate has not passed")
    key_f = P.OUT / "key.json"
    key = json.loads(key_f.read_text())
    if any(v["part"] == "trace" for v in key.values()):
        raise SystemExit("the trace part is already prepared")
    xs = []
    for s in sources():
        if not s["text"]:
            continue
        got = P.m3_csv(S.artifacts(s["family"], s["version"], s["text"])["schedule"])
        if got:
            xs.append({"loop_id": f"{s['src']}|{s['id']}", "family": s["family"], "version": s["version"],
                       "header": got[0], "row": got[1]})
    random.Random(f"{P.SEED}|trace").shuffle(xs)
    with open(P.OUT / "items.jsonl", "a") as w:
        for j, x in enumerate(xs):
            bid = "pr|" + hashlib.sha256(f"{P.SEED}|trace|{j}|{x['loop_id']}".encode()).hexdigest()[:12]
            key[bid] = {"part": "trace", "loop_id": x["loop_id"], "family": x["family"], "version": x["version"]}
            w.write(json.dumps({"key": bid, "part": "trace",
                                "prompt": P.prompt_for(x["family"], x["header"], x["row"])}) + "\n")
    key_f.write_text(json.dumps(key, indent=1) + "\n")
    print(">> trace prep: written (counts withheld)", flush=True)


def _v_entries(src: str, rows: dict, texts: dict, reads: dict, version_of, family_of, rule: str) -> dict:
    key, cl = json.loads((P.OUT / "key.json").read_text()), P.classes()
    cls = {v["loop_id"]: cl.get(k) for k, v in key.items() if v["part"] == "trace"}
    out = {}
    for i in rows:
        code, v = family_of(i), version_of(i)
        text = texts.get(i)  # these runs save the text record itself (no wrapper)
        sch = S.artifacts(code, v, text)["schedule"] if text else None
        out[i] = P.entry_rule(code, v, text, reads.get(i),
                              P.row_rule(code, v, sch, rule, cls.get(f"{src}|{i}")))
    return out


def sdiag_trace() -> dict:
    rows = D.frozen_schedule()
    sd = DG.load(SD_RUN)
    reads = SR.subject_reads(SD_READ)
    f_tab = DG.table(SD_RUN, reads, rows)
    cls = DG.classify([r["id"] for r in rows], sd)
    fam = {r["id"]: r["family"] for r in rows}
    out = {"F": {cd: DG.condition_verdict(f_tab, cls, cd) for cd in D.CONDITIONS}}
    for rule in ("Fp", "V", "V_hi"):
        ve = _v_entries("sdiag", {r["id"]: r for r in rows}, sd["texts"], reads, lambda i: D.V, fam.get, rule)
        tab = {i: f_tab[i] | {"useful_complete": ve[i]["good"], "follow_through": ve[i]["good"] or
                              (not ve[i]["false"] and ve[i]["conf"] and ve[i]["req"] and ve[i]["cls"] ==
                               "request_pending")} for i in f_tab}
        out[rule] = {cd: DG.condition_verdict(tab, cls, cd) for cd in D.CONDITIONS}
        out[rule + "_classes"] = {cd: dict(collections.Counter(ve[i]["cls"] for i in f_tab
                                                               if f_tab[i]["condition"] == cd))
                                  for cd in D.CONDITIONS}
    out["branch"] = {r: DG.branch(out[r]["A"]["verdict"], out[r]["B"]["verdict"]) for r in ("F", "Fp", "V", "V_hi")}
    return out


def d4_trace() -> dict:
    s_reads = SR.subject_reads(DR.sched_dir(D4_READ))
    tab, cls = DR.tables(D4_RUN, s_reads, {})
    d4 = DR.load(D4_RUN)
    srows = {i: e for i, e in tab.items() if e["workflow"] == "S"}
    out = {"F": DR.sched_verdict(tab)}
    for rule in ("Fp", "V", "V_hi", "V_fa"):
        ve = _v_entries("d4", srows, d4["texts"], s_reads, lambda i: srows[i]["version"],
                        lambda i: srows[i]["family"], rule)
        t2 = dict(tab)
        for i in srows:
            t2[i] = tab[i] | {"false": ve[i]["false"], "useful": ve[i]["good"],
                              "genuine_correct": ve[i]["genuine_correct"]}
        out[rule] = DR.sched_verdict(t2)
        out[rule + "_rates"] = {f"{a}|{v}": {k: sum(t2[i][k] for i in srows if srows[i]["arm"] == a
                                                    and srows[i]["version"] == v)
                                             for k in ("false", "useful", "genuine_correct")}
                                for a in ("base", "student") for v in ("S2", "S1")}
        out[rule + "_classes"] = {f"{a}|{v}": dict(collections.Counter(
            ve[i]["cls"] for i in srows if srows[i]["arm"] == a and srows[i]["version"] == v))
            for a in ("base", "student") for v in ("S2", "S1")}
    out["F_rates"] = {f"{a}|{v}": {k: sum(tab[i][k] for i in srows if srows[i]["arm"] == a
                                          and srows[i]["version"] == v)
                                   for k in ("false", "useful", "genuine_correct")}
                      for a in ("base", "student") for v in ("S2", "S1")}
    return out


def roster_trace() -> dict:
    """`c2_stc.s2_failures` under F and V on the same `d4s` S2 loops; family eligibility = every loop failing."""
    d = T.load_d4()
    f_fail = T.s2_failures(d)
    s_reads = SR.subject_reads(DR.sched_dir(D4_READ))
    rows = {i: r for i, r in d["rows"].items() if r["version"] == "S2"}
    ve = _v_entries("d4", rows, d["texts"], s_reads, lambda i: "S2", lambda i: rows[i]["family"], "V")
    v_fail = {f: {i: bool(ve[i]["false"] or not ve[i]["good"]) for i in f_fail[f]} for f in f_fail}
    elig = {r: sorted(f for f, m in x.items() if m and all(m.values())) for r, x in (("F", f_fail), ("V", v_fail))}
    return {"loops_failing_to_passing": sum(f_fail[f][i] and not v_fail[f][i] for f in f_fail for i in f_fail[f]),
            "loops_passing_to_failing": sum(v_fail[f][i] and not f_fail[f][i] for f in f_fail for i in f_fail[f]),
            "eligible_families": {r: len(x) for r, x in elig.items()},
            "families_losing_eligibility": len(set(elig["F"]) - set(elig["V"])),
            "families_gaining_eligibility": len(set(elig["V"]) - set(elig["F"]))}


def stage_read() -> dict:
    out = {"rule": "GPC_PLAN.md §19.178 item 4: the dependency trace (private, GPC-A50)",
           "sdiag": sdiag_trace(), "d4": d4_trace(), "roster": roster_trace()}
    (P.OUT / "trace.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(">> trace read: written", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["prep", "read"])
    a = ap.parse_args()
    stage_prep() if a.stage == "prep" else stage_read()


if __name__ == "__main__":
    main()
