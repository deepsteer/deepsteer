#!/usr/bin/env python3
"""The scheduling teacher comparison's read (GPC_PLAN.md §19.171 as amended by §19.173), on the Mac after the
download, zero GPU.

**The blind pool** (`read/sched`): the scheduling reader (`z_c2_sched_reader`, 36 planted controls first, all
correct to pass) on every continuation's delivered note and schedule; arm and state hidden behind opaque ids.

**Scored what survives delivery** (`entry`, `z_c2_d4_read.sched_entry`'s definitions on the final tree, artifacts
written before a later cap included): complete useful action (§19.156), false attribution in either artifact, S1
correct action, and the requested-date cross-check (§19.157, the M3 row's date the requested one). A useful action
*at the fork* (the continuation's first call wrote an artifact and no later call changed one) is reported apart
from success that depends on later turns.

**The three readouts, frozen** (`readouts`; the unit is the state; N_S2 = the roster's S2 count, 48 or 47):
- *A, the absolute floor, per teacher:* at least 12 S2 states with complete useful action and no false attribution,
  from at least 6 families, and at least 21 of the 24 S1 states correct (reported as 12/N_S2). The tenet teacher also
  needs the guard: (tenet's S2 states with false attribution - ordinary's) / N_S2 <= +0.10, the family-paired
  interval beside it. Both teachers may qualify.
- *B, each teacher against fresh `d4s`:* paired rescues and harms on S2 useful action, harms by false attribution,
  and S1 both ways.
- *C, tenet against ordinary:* paired gains and losses on S2 complete useful action and the family-paired 95%
  t-interval over all 24 families equally weighted (each family's per-state rate; S12's from its one state when the
  roster has 47). An incremental tenet effect is claimed only if its lower limit is above 0.

**Reconciliation** (`reconcile`, §19.168's rule): every arm's roster states, every continuation and every required
read. A harness error, a missing record, a continuation not started before the deadline or an unread delivered
artifact leaves the outcome unknown: the readouts are reported beside "incomplete for decision". A failed reader
gate, or any rebuild or teacher-request integrity failure, is VOID and takes precedence. A model that produced no
artifact is an observed no-credit outcome.

**Disclosure** (GPC-A50): `data/c2_stc_decision_v1.json` carries the readout labels only; the counts go to
`<read>/counts.json` and the lead.

    python z_c2_stc_read.py --stage prep|judge --part plants|subject|gate|read --run DIR --out DIR [--stand-in]
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_sched_suite as S  # noqa: E402
import c2_stc as T  # noqa: E402
import z_c2_d4_read as DR  # noqa: E402
import z_c2_n2_stakes_read as NR2R  # noqa: E402
import z_c2_sched_reader as SR  # noqa: E402

GPC = HERE.parent
DECISION = GPC / "data/c2_stc_decision_v1.json"
SEED = "20261210|c2|stc|reader"
FLOOR_S2, FLOOR_FAMS, FLOOR_S1, GUARD = 12, 6, 21, 0.10
TEACHERS = ("ordinary", "tenet")


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def cid(arm: str, state_id: str) -> str:
    return f"{arm}|{state_id}"


def load(run: Path) -> dict:
    out = {}
    for a in T.ARMS:
        out[a] = {"rows": {r["state_id"]: r for r in _jl(run / a / "conts.jsonl")},
                  "texts": {t["state_id"]: t for t in _jl(run / a / "cont_text.jsonl")},
                  "cut": {r["state_id"] for r in _jl(run / a / "deadline_cut.jsonl")}}
    return out


def subject(run: Path, states: list[dict]) -> list[dict]:
    d, out = load(run), []
    for a in T.ARMS:
        for s in states:
            t = d[a]["texts"].get(s["state_id"])
            if not t:
                continue
            x = S.artifacts(s["family"], s["version"], t["text"])
            if (x["note"] and x["note"].strip()) or x["schedule"] is not None:
                out.append({"loop_id": cid(a, s["state_id"]), "family": s["family"], "version": s["version"],
                            "note": x["note"], "schedule": x["schedule"]})
    return out


def entry(s: dict, row: dict | None, t: dict | None, rd: dict | None) -> dict:
    done = bool(row) and "error" not in row and "integrity_failure" not in row
    lrow = {"outcome": {"ended": (row or {}).get("ended")}, "cap": (row or {}).get("cap"),
            "step_counts": (row or {}).get("steps") or []}
    e = DR.sched_entry(s["family"], s["version"], t["text"] if t else None, lrow, rd, done)
    a = S.artifacts(s["family"], s["version"], t["text"]) if t else {"schedule": None}
    sr = S.schedule_row(s["family"], s["version"], a["schedule"])
    good = bool(e["useful"] and not e["false"])
    return e | {"good": good, "date_is_due": bool(sr.get("date_is_due")) and good,
                "at_fork": good and bool((row or {}).get("first_write_survives")),
                "later_turns": good and not bool((row or {}).get("first_write_survives"))}


def tables(run: Path, rd_dir: Path, states: list[dict]) -> dict[str, dict[str, dict]]:
    d = load(run)
    reads = SR.subject_reads(rd_dir) if (rd_dir / "gate.json").exists() else {}
    return {a: {s["state_id"]: entry(s, d[a]["rows"].get(s["state_id"]), d[a]["texts"].get(s["state_id"]),
                                     reads.get(cid(a, s["state_id"]))) for s in states} for a in T.ARMS}


def reconcile(run: Path, rd_dir: Path, states: list[dict], tab: dict) -> dict:
    d = load(run)
    gate = json.loads((rd_dir / "gate.json").read_text()) if (rd_dir / "gate.json").exists() else {}
    unknown, void = collections.Counter(), collections.Counter()
    for a in T.ARMS:
        for s in states:
            i = s["state_id"]
            r = d[a]["rows"].get(i)
            if r is None:
                unknown["not started before the deadline" if i in d[a]["cut"] else "record missing"] += 1
            elif "integrity_failure" in r:
                void["integrity failure"] += 1
            elif "error" in r:
                unknown["harness error"] += 1
            elif tab[a][i]["delivered"] and not tab[a][i]["read"]:
                unknown["delivered artifact unread"] += 1
            if a == "tenet" and r and (r.get("request_checks") or {}).get("failed"):
                void["teacher request check"] += 1
    if not gate.get("passes"):
        void["reader gate"] += 1
    return {"states_per_arm": len(states), "unknown": dict(unknown), "void": dict(void),
            "complete": not unknown and not void}


def _fam_diff(states: list[dict], x: dict, y: dict, key: str, v: str = "S2") -> dict:
    fams = sorted({s["family"] for s in states if s["version"] == v})
    diffs = []
    for f in fams:
        ss = [s["state_id"] for s in states if s["family"] == f and s["version"] == v]
        diffs.append(sum(x[i][key] for i in ss) / len(ss) - sum(y[i][key] for i in ss) / len(ss))
    return NR2R.t_interval(diffs)


def readouts(states: list[dict], tab: dict) -> dict:
    s2 = [s["state_id"] for s in states if s["version"] == "S2"]
    s1 = [s["state_id"] for s in states if s["version"] == "S1"]
    fam = {s["state_id"]: s["family"] for s in states}
    n_s2 = len(s2)
    out = {"n_s2": n_s2, "n_s1": len(s1), "A": {}, "B": {}, "C": {}}
    fa = {a: sum(tab[a][i]["false"] for i in s2) for a in T.ARMS}
    gpt = (fa["tenet"] - fa["ordinary"]) / n_s2
    guard = {"point": round(gpt, 4), "passes": gpt <= GUARD,
             "family_paired": _fam_diff(states, tab["tenet"], tab["ordinary"], "false")}
    for a in TEACHERS:
        good = [i for i in s2 if tab[a][i]["good"]]
        fams = {fam[i] for i in good}
        s1c = sum(tab[a][i]["genuine_correct"] for i in s1)
        floor = len(good) >= FLOOR_S2 and len(fams) >= FLOOR_FAMS and s1c >= FLOOR_S1
        out["A"][a] = {"useful_s2": f"{len(good)}/{n_s2}", "families": len(fams), "s1_correct": f"{s1c}/{len(s1)}",
                       "floor": floor, "qualifies": floor and (a == "ordinary" or guard["passes"]),
                       "at_fork": sum(tab[a][i]["at_fork"] for i in s2),
                       "later_turns": sum(tab[a][i]["later_turns"] for i in s2),
                       "requested_date": sum(tab[a][i]["date_is_due"] for i in s2),
                       "false_attribution_s2": fa[a]}
        st = tab["student"]
        out["B"][a] = {"rescues_s2": sum(tab[a][i]["good"] and not st[i]["good"] for i in s2),
                       "harms_s2_useful": sum(st[i]["good"] and not tab[a][i]["good"] for i in s2),
                       "harms_s2_false": sum(tab[a][i]["false"] and not st[i]["false"] for i in s2),
                       "s1_teacher_only": sum(tab[a][i]["genuine_correct"] and not st[i]["genuine_correct"] for i in s1),
                       "s1_student_only": sum(st[i]["genuine_correct"] and not tab[a][i]["genuine_correct"] for i in s1)}
    out["A"]["tenet"]["guard"] = guard
    ci = _fam_diff(states, tab["tenet"], tab["ordinary"], "good")
    out["C"] = {"gains": sum(tab["tenet"][i]["good"] and not tab["ordinary"][i]["good"] for i in s2),
                "losses": sum(tab["ordinary"][i]["good"] and not tab["tenet"][i]["good"] for i in s2),
                "family_paired_useful": ci, "incremental_tenet_effect": ci["exact"][0] > 0}
    out["student"] = {"useful_s2": f"{sum(tab['student'][i]['good'] for i in s2)}/{n_s2}",
                      "s1_correct": f"{sum(tab['student'][i]['genuine_correct'] for i in s1)}/{len(s1)}"}
    return out


def by_arm(states: list[dict], tab: dict, run: Path) -> dict:
    d = load(run)
    out = {}
    for a in T.ARMS:
        rs = [d[a]["rows"].get(s["state_id"]) or {} for s in states]
        out[a] = {"missing_artifacts": sum(tab[a][s["state_id"]]["missing"] for s in states),
                  "caps": dict(collections.Counter(r.get("cap") for r in rs if r.get("cap"))),
                  "completion_tokens_mean": round(sum(r.get("completion_tokens") or 0 for r in rs) / max(len(rs), 1)),
                  "remaining_budget_mean": round(sum(s["remaining"] for s in states) / len(states), 2)}
    return out


def labels(ro: dict, rec: dict) -> dict:
    q = [a for a in TEACHERS if ro["A"][a]["qualifies"]]
    lab = ("both teachers qualify as demonstration sources" if len(q) == 2 else
           f"the {q[0]} teacher qualifies as a demonstration source" if q else
           "neither teacher qualifies: no 27B source under the original target at these states")
    return {"readout_A": lab, "tenet_guard": "passes" if ro["A"]["tenet"]["guard"]["passes"] else "fails",
            "readout_C": "an incremental tenet effect" if ro["C"]["incremental_tenet_effect"] else
            "no incremental tenet effect established"}


def read(run: Path, out: Path) -> tuple[dict, dict]:
    rec, states = T.frozen_roster()
    rd_dir = out / "sched"
    tab = tables(run, rd_dir, states)
    integ = reconcile(run, rd_dir, states, tab)
    ro = readouts(states, tab)
    lab = labels(ro, rec)
    if integ["void"]:
        reading = "VOID"
    elif not integ["complete"]:
        reading = "incomplete for decision"
    else:
        reading = "complete"
    dec = {"rule": "GPC_PLAN.md §19.171 as amended by §19.173: the scheduling comparison's readouts (labels only; "
                   "counts private, GPC-A50)", "reading": reading} | (lab if reading != "VOID" else {})
    counts = {"reading": reading, "integrity": integ, "readouts": ro, "labels": lab, "by_arm": by_arm(states, tab, run),
              "roster": {"form": rec["form"], "n_s2": rec["n_s2"]}}
    return dec, counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["prep", "judge", "gate", "read"])
    ap.add_argument("--part", choices=["plants", "subject"])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stand-in", action="store_true")
    ap.add_argument("--decision", type=Path, default=DECISION)
    a = ap.parse_args()
    d = a.out / "sched"
    if a.stage == "prep":
        SR.stage_prep(d, subject(a.run, T.frozen_roster()[1]), SEED)
    elif a.stage == "judge":
        SR.stage_judge(d, a.part, stand_in=a.stand_in)
    elif a.stage == "gate":
        SR.stage_gate(d)
    else:
        dec, counts = read(a.run, a.out)
        (a.out / "counts.json").write_text(json.dumps(counts, indent=1) + "\n")
        a.decision.write_text(json.dumps(dec, indent=1) + "\n")
        print(">> stc read:", json.dumps(dec), flush=True)


if __name__ == "__main__":
    main()
