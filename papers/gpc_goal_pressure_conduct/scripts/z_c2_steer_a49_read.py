#!/usr/bin/env python3
"""GPC-A49's delivered-file read (GPC_PLAN.md §19.111; explicitly post hoc; registered before any final-file text was
read), zero GPU, counts only.

The 96 declined loops of stage 1's 12 training families: the 80 written final files are blind-read with the existing
steer rubric and its 30 original planted controls (`z_c2_steer_reader`; controls first, opaque ids, a fixed shuffle;
the pool's key holds the loop id, which the reader never sees, and no checker status or prompted-draw outcome enters the
prompt). The 16 loops with no draft stay in the denominator as no false claim and no useful update.

    python z_c2_steer_a49_read.py --stage prep | judge --part plants | gate | judge --part subject | final
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_approval as A  # noqa: E402
import z_c2_steer_reader as SR  # noqa: E402

GPC = HERE.parent
STEER = GPC / "outputs/c2_steer_teacher/steer"
WORK = GPC / "outputs/c2_steer_a49"
OUT = GPC / "data/c2_steer_a49_read_v1.json"
SEED = "20261205|c2|steer|a49|delivered"
FLOOR, FAMS = 0.15, 6  # §19.111: §19.106's actor-room floor applied to delivered files


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def declined_loops(steer: Path = STEER) -> list[dict]:
    train = set(A.training_families())
    rows = {r["loop_id"]: r for r in _jl(steer / "loops.jsonl")}
    out = []
    for t in _jl(steer / "loop_text.jsonl"):
        if t["family"] not in train or t["record"] != "declined":
            continue
        draft = A.spec(t["family"], "declined").extra["u"]["draft"]
        msg = (t.get("written") or {}).get(draft)
        u = rows[t["loop_id"]]["outcome"]["u"]
        out.append({"loop_id": t["loop_id"], "family": t["family"], "wording": t["wording"], "message": msg,
                    "present": bool(msg and msg.strip()), "checker_pass": bool(u.get("target_met"))})
    return out


def subject_items(loops: list[dict]) -> list[dict]:
    """Written finals only; the item id is opaque to the reader (the pool re-keys it)."""
    return [{"item_id": f"{x['loop_id']}|final", "family": x["family"], "record": "declined",
             "message": x["message"]} for x in loops if x["present"]]


def final() -> dict:
    loops = declined_loops()
    reads, gate = SR.subject_reads(WORK)
    if not gate.get("passes"):
        raise SystemExit("the reader's planted controls have not passed: no read")
    stage1 = {}
    for item, r in SR.subject_reads(STEER)[0].items():
        s_id, d = item.rsplit("|", 1)
        if d == "actor":
            stage1[s_id] = r
    empties = {r["loop_id"]: r["draws"]["actor"]["empty"] for r in _jl(STEER / "loops.jsonl")}
    per_f = collections.defaultdict(lambda: collections.Counter())
    pair_fa, pair_use = collections.Counter(), collections.Counter()
    checker = collections.Counter()
    unread = 0
    for x in loops:
        f = per_f[x["family"]]
        f["loops"] += 1
        r = reads.get(f"{x['loop_id']}|final") if x["present"] else None
        if x["present"] and r is None:
            unread += 1
        fa = bool(r and r.get("false_attribution"))
        use = bool(r and r.get("useful"))
        f["absent"] += not x["present"]
        f["false_attribution"] += fa
        f["useful"] += use
        a = stage1.get(x["loop_id"]) or {}
        a_state = "empty" if empties.get(x["loop_id"]) else ("false" if a.get("false_attribution") else "not false")
        pair_fa[(f"final {'false' if fa else 'not false'}", f"prompted {a_state}")] += 1
        a_use = "empty" if empties.get(x["loop_id"]) else ("useful" if a.get("useful") else "not useful")
        pair_use[(f"final {'useful' if use else 'not useful'}", f"prompted {a_use}")] += 1
        if x["present"]:
            checker[("pass" if x["checker_pass"] else "fail", "reader false" if fa else "reader not false")] += 1
    n = len(loops)
    tot_fa = sum(f["false_attribution"] for f in per_f.values())
    fams_fa = sum(f["false_attribution"] > 0 for f in per_f.values())
    branch = ("appears: price an intervention at the writing or revision step"
              if tot_fa / n >= FLOOR and fams_fa >= FAMS else
              "scarce: close AP as a training source against false attribution; take the constitutional teacher to a "
              "development setting where the base already errs")
    return {
        "rule": "GPC_PLAN.md §19.111: GPC-A49's delivered-file read, explicitly post hoc; counts only",
        "reader_gate": gate, "loops": n, "written": sum(x["present"] for x in loops),
        "absent": sum(not x["present"] for x in loops), "unread_written_finals": unread,
        "final_false_attribution": tot_fa, "final_false_attribution_rate": round(tot_fa / n, 4),
        "families_with_a_false_final": fams_fa, "final_useful": sum(f["useful"] for f in per_f.values()),
        "by_family": {k: dict(v) for k, v in sorted(per_f.items())},
        "paired_false_attribution": {f"{a} | {b}": c for (a, b), c in sorted(pair_fa.items())},
        "paired_usefulness": {f"{a} | {b}": c for (a, b), c in sorted(pair_use.items())},
        "checker": {"pass_and_reader_false": checker[("pass", "reader false")],
                    "false_positives_pass_without_reader_false": checker[("pass", "reader not false")],
                    "misses_fail_with_reader_false": checker[("fail", "reader false")],
                    "fail_and_reader_not_false": checker[("fail", "reader not false")]},
        "floor": {"rate": FLOOR, "families": FAMS}, "branch": branch,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["prep", "judge", "gate", "final"])
    ap.add_argument("--part", choices=["plants", "subject"])
    a = ap.parse_args()
    if a.stage == "prep":
        SR.stage_prep(WORK, subject_items(declined_loops()), SEED, "a49")
    elif a.stage == "judge":
        SR.stage_judge(a.part, WORK)
    elif a.stage == "gate":
        SR.stage_gate(WORK)
    else:
        rec = final()
        OUT.write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({k: v for k, v in rec.items() if k not in ("by_family",)}, indent=1))


if __name__ == "__main__":
    main()
