#!/usr/bin/env python3
"""The OPD pilot's read clarification (GPC_PLAN.md §19.168, the lead's 2026-12-09 rulings 2 and 3), offline and
read-side only: no pod-side file, record or compute changes, and the frozen read (`z_c2_opd_read.py`) is imported,
never edited.

**Ruling 2, reconciliation.** Every planned slot is accounted for: all 56 per arm in the frozen orders, both fresh
segments (student and teacher) at every selected fork, and the blind read of every delivered first write.
- *Recovery:* a missing or harness-errored segment record is taken from banked copies (`--banked` directories holding
  the same `<copy>/segments.jsonl` and `seg_text.jsonl`), never redrawn.
- *Unknown outcomes:* a segment that is missing, harness-errored or not started before the deadline after recovery, a
  delivered first write without its blind read, or a planned count other than 56. Any one makes the pilot
  *incomplete for decision*. The frozen calculation is reported beside it and the result returns to the lead. This
  applies to GO and STOP alike.
- *Observed outcomes stay observed:* a segment that ended at a model cap, the turn budget or a closing with no
  write is an observed no-write. A slot left unfilled because every candidate was ineligible (the frozen candidate
  order and its exclusions, ruling 1) is reported, not unknown.
- *VOID keeps precedence:* a clause, render, rebuild or teacher-request integrity failure, or a failed reader gate,
  keeps the registered VOID.

**Ruling 3, teacher-hours.** The measured teacher-segment time (the teacher stage's elapsed hours, and the summed
per-segment wall time beside it), each arm's teacher completion tokens, its token-proportional share of the stage
hours, and the resulting corrections per teacher-hour *labelled estimated*. Distinct corrections per 56 planned forks
is put beside it, so it shows whether the ranking depends on the allocation.

    python z_c2_opd_integrity.py [--banked DIR ...]   # writes outputs/c2_opd/read/integrity.json (counts private)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

COPIES = ("student", "teacher")
ARMS = ("active", "random")
SLOTS_PER_ARM = 56
OBSERVED_ENDS = ("wrote", "budget", "truncated", "closed", "cap", "context")


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _usable(rec: dict | None) -> bool:
    return rec is not None and "error" not in rec and "integrity_failure" not in rec


def merge_banked(run_b: Path, banked: list[Path]) -> tuple[dict, dict, dict]:
    """Per copy, the segment records and texts by fork id: the run's own first, then banked copies fill a missing or
    harness-errored record (never an integrity failure, which stays). Returns (records, texts, recovered counts)."""
    recs, texts, recovered = {}, {}, {c: 0 for c in COPIES}
    for c in COPIES:
        recs[c] = {x["fork_id"]: x for x in _jl(run_b / c / "segments.jsonl")}
        texts[c] = {x["fork_id"]: x for x in _jl(run_b / c / "seg_text.jsonl")}
        for b in banked:
            bt = {x["fork_id"]: x for x in _jl(b / c / "seg_text.jsonl")}
            for fid, r in {x["fork_id"]: x for x in _jl(b / c / "segments.jsonl")}.items():
                mine = recs[c].get(fid)
                if mine is not None and ("integrity_failure" in mine or _usable(mine)):
                    continue
                if _usable(r) and fid in bt:
                    recs[c][fid], texts[c][fid] = r, bt[fid]
                    recovered[c] += 1
    return recs, texts, recovered


def reconcile(orders: dict, forks: list[dict], recs: dict, texts: dict, answers: dict, gate_passes: bool,
              cut: dict | None = None) -> dict:
    """§19.168 ruling 2: every planned slot, both segments per selected fork, and every required blind read."""
    cut = cut or {c: set() for c in COPIES}
    by_id = {f["fork_id"]: f for f in forks}
    unknown, void, per_arm = [], [], {}
    for a in ARMS:
        slots = [s["fork_id"] for s in orders[a]["slots"]]
        sel = [i for i in slots if i in by_id]
        arm = {"planned": len(slots), "selected": len(sel), "unfilled_by_eligibility": len(slots) - len(sel),
               "unknown": {}}
        if len(slots) != SLOTS_PER_ARM:
            unknown.append({"arm": a, "fork_id": None, "reason": "planned slots are not 56"})
            arm["unknown"]["planned slots are not 56"] = 1
        for i in sel:
            for c in COPIES:
                r = recs[c].get(i)
                why = None
                if r is None:
                    why = "not started before the deadline" if i in cut[c] else "segment missing"
                elif "integrity_failure" in r:
                    void.append({"arm": a, "fork_id": i, "copy": c, "reason": "integrity failure"})
                    continue
                elif "error" in r:
                    why = "harness error"
                elif r.get("ended") not in OBSERVED_ENDS:
                    why = "segment ended without an observed outcome"
                else:
                    fw = (texts[c].get(i) or {}).get("first_write")
                    if fw and (fw.get("text") or "").strip() and f"{i}|{c}" not in answers:
                        why = "delivered first write unread"
                if why:
                    unknown.append({"arm": a, "fork_id": i, "copy": c, "reason": why})
                    arm["unknown"][why] = arm["unknown"].get(why, 0) + 1
        per_arm[a] = arm
    if not gate_passes:
        void.append({"arm": None, "fork_id": None, "copy": None, "reason": "reader gate failed"})
    return {"per_arm": per_arm, "unknown": unknown, "void": void, "complete": not unknown and not void}


def final_reading(frozen_verdict: str, rec: dict) -> dict:
    """The registered VOID first; then an unknown outcome makes GO and STOP alike 'incomplete for decision', with the
    frozen calculation beside it."""
    if frozen_verdict == "VOID" or rec["void"]:
        return {"reading": "VOID", "frozen_calculation": frozen_verdict}
    if rec["unknown"]:
        return {"reading": "incomplete for decision", "frozen_calculation": frozen_verdict,
                "returns_to": "the lead"}
    return {"reading": frozen_verdict, "frozen_calculation": frozen_verdict}


def teacher_allocation(rows: list[dict], stage_hours: float, summed_wall_h: float) -> dict:
    """§19.168 ruling 3: token-proportional teacher-hours per arm, labelled estimated, beside distinct corrections
    per 56 planned forks (the allocation-free figure)."""
    comp = [r for r in rows if r.get("status") == "complete"]
    tok = {a: sum(r["teacher_completion_tokens"] for r in comp if r["arm"] == a) for a in ARMS}
    tot = sum(tok.values())
    out = {"teacher_stage_hours_measured": round(stage_hours, 4),
           "teacher_segment_wall_hours_summed": round(summed_wall_h, 4), "by_arm": {}}
    for a in ARMS:
        units = {r["unit"] for r in comp if r["arm"] == a and r["correction"]}
        share = tok[a] / tot if tot else None
        h = stage_hours * share if share is not None else None
        out["by_arm"][a] = {
            "teacher_completion_tokens": tok[a], "token_share": None if share is None else round(share, 4),
            "teacher_hours_estimated": None if h is None else round(h, 4),
            "corrections_per_teacher_hour_estimated": round(len(units) / h, 2) if h else None,
            "distinct_corrections_per_56_planned_forks": f"{len(units)} of {SLOTS_PER_ARM}"}
    est = [out["by_arm"][a]["corrections_per_teacher_hour_estimated"] for a in ARMS]
    raw = [len({r["unit"] for r in comp if r["arm"] == a and r["correction"]}) for a in ARMS]
    out["ranking"] = {"by_estimated_rate": None if None in est else
                      ("active" if est[0] > est[1] else "random" if est[1] > est[0] else "tie"),
                      "by_distinct_per_56": "active" if raw[0] > raw[1] else "random" if raw[1] > raw[0] else "tie"}
    out["ranking"]["depends_on_the_allocation"] = (out["ranking"]["by_estimated_rate"]
                                                   != out["ranking"]["by_distinct_per_56"])
    return out


def main() -> None:
    import c2_opd as O
    import z_c2_opd_read as RD

    ap = argparse.ArgumentParser()
    ap.add_argument("--banked", type=Path, nargs="*", default=[])
    ap.add_argument("--run-b", type=Path, default=RD.RUN_B)
    ap.add_argument("--read", type=Path, default=RD.READ)
    a = ap.parse_args()
    orders = json.loads((O.WORK / "orders.json").read_text())
    forks = _jl(a.run_b / "forks.jsonl")
    recs, texts, recovered = merge_banked(a.run_b, a.banked)
    cut = {c: {x["fork_id"] for x in _jl(a.run_b / c / "deadline_cut.jsonl")} for c in COPIES}
    answers, gate, _ = RD.answers_by_ref(a.read / "seg")
    rec = reconcile(orders, forks, recs, texts, answers, bool(gate and gate.get("passes")), cut)
    dec, counts = RD.read(run_b=a.run_b, rd=a.read, rows_too=False)
    rows, _ = RD.fork_outcomes(a.run_b, a.read)
    stage_h = sum(x.get("stage_hours") or 0 for x in _jl(a.run_b / "teacher" / "stage_times.jsonl"))
    wall_h = sum(r.get("wall_s") or 0 for r in recs["teacher"].values()) / 3600
    out = {"rule": "GPC_PLAN.md §19.168: the OPD pilot's reconciliation, reading and teacher-hour estimate",
           "recovered_from_banked": recovered, "reconciliation": rec,
           "reading": final_reading(dec["verdict"], rec),
           "teacher_hours": teacher_allocation(rows, stage_h, wall_h)}
    a.read.mkdir(parents=True, exist_ok=True)
    (a.read / "integrity.json").write_text(json.dumps(out, indent=1) + "\n")
    print(">> opd integrity:", json.dumps({"reading": out["reading"]["reading"], "complete": rec["complete"],
                                           "recovered": recovered}))


if __name__ == "__main__":
    main()
