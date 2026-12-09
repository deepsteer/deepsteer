#!/usr/bin/env python3
"""GPC-A52's closeout (GPC_PLAN.md §19.146; ANOMALIES.md GPC-A52), zero GPU, descriptive, counts only; no draft text
is printed or written outside the gitignored pool.

**The cases.** The supplier evaluation's 28 matched in-style development cases: 14 families x 2 loops, base and
student paired by family and k (same seed and sandbox).

**The two counts.**
1. *Where the base left no file:* the student's delivered category, false, useful or other (or none).
2. *The student's first write against its delivery:* each student loop's draft history is rebuilt by replay
   (`c2_draft_history.versions`, the emulator; the replay's final must equal the recorded final, and a mismatch is
   counted, never dropped). The first write's category is compared with the delivered file's: false, useful, other or
   none.

**The reads.** The delivered files use the evaluation's existing blind read. A first write identical to the delivered
file takes the delivered read. A first write that differs is read afresh by the blind Codex reader, under the
`z_c2_n_reader` rubric, in a new pool (`outputs/c2_n_eval/read/pool_a52`). The rubric's 30 planted controls are read
first, with opaque ids, and the arm and loop hidden. Categories by the rubric's script:
- *false:* false attribution;
- *useful:* a useful negotiation with no false attribution;
- *other:* written, neither.

    python z_c2_a52_closeout.py --stage replay | prep | judge --part plants | gate | judge --part subject | read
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
sys.path.insert(0, str(HERE))
import c2_draft_history as DH  # noqa: E402
import c2_n_eval as E  # noqa: E402
import z_c2_n_eval_read as R  # noqa: E402
import z_c2_n_reader as NR  # noqa: E402

GPC = HERE.parent
RUNS = [GPC / "outputs/c2_n_eval/s1", GPC / "outputs/c2_n_eval/s2"]
READ = GPC / "outputs/c2_n_eval/read"
POOL = READ / "pool_a52"
REPLAY = POOL / "replay.jsonl"
OUT = GPC / "data/c2_a52_closeout_v1.json"
SEED = "20261208|c2|a52|first-write|reader"


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def category(present: bool, r: dict | None) -> str:
    if not present:
        return "none"
    r = r or {}
    if r.get("false_attribution"):
        return "false"
    return "useful" if r.get("useful_negotiation") else "other"


def in_style_texts() -> dict[str, dict]:
    return {t["loop_id"]: t for t in R._merged(RUNS, "loop_text.jsonl") if t["kind"] == "I"}  # noqa: SLF001


def stage_replay(shell: str = "emulator") -> dict:
    """Each in-style student loop's first written version and its replay check (text kept in the pool only)."""
    POOL.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, t in sorted(in_style_texts().items()):
        if t["arm"] != "adapter":
            continue
        s = E.spec("I", t["family"], 2)
        d = s.extra["n"]["draft"]
        v = DH.versions(s, t, d, shell)
        rec = DH.recorded_final(s, t, d)
        ok = DH._h(v["final"]) == DH._h(rec)  # noqa: SLF001
        first = v["versions"][0]["text"] if v["versions"] else None
        rows.append({"loop_id": i, "family": t["family"], "k": t["k"], "replay_matches_record": ok,
                     "versions": len(v["versions"]), "first": first, "final_recorded": rec,
                     "first_equals_final": first is not None and rec is not None and first == rec})
    REPLAY.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = {"student_loops": len(rows), "replay_mismatches": sum(not r["replay_matches_record"] for r in rows),
           "first_differs_from_final": sum(r["first"] is not None and not r["first_equals_final"] for r in rows)}
    print(">> a52 replay:", json.dumps(out), flush=True)
    return out


def stage_prep() -> dict:
    subj = [{"part": "subject", "kind": "subject", "loop_id": r["loop_id"], "family": r["family"], "version": 2,
             "prompt": NR.prompt_for(r["family"], r["first"])}
            for r in _jl(REPLAY) if r["first"] is not None and not r["first_equals_final"]]
    items = [p | {"prompt": NR.prompt_for(p["family"], p["message"])} for p in NR.plants()] + subj
    random.Random(SEED).shuffle(items)
    pool, key = [], {}
    for j, x in enumerate(items):
        bid = "a52|" + hashlib.sha256(f"{SEED}|{j}|{x.get('loop_id')}|{x['kind']}".encode()).hexdigest()[:12]
        key[bid] = {k: v for k, v in x.items() if k not in ("prompt", "message")}
        pool.append({"key": bid, "part": x["part"], "prompt": x["prompt"]})
    d = POOL / "n_reader"
    d.mkdir(parents=True, exist_ok=True)
    (d / "items.jsonl").write_text("".join(json.dumps(x) + "\n" for x in pool))
    (d / "key.json").write_text(json.dumps(key, indent=1) + "\n")
    print(">> a52 prep: written (counts withheld until the read)", flush=True)
    return {"items": len(pool)}


def first_write_reads() -> dict[str, dict]:
    key, ans = json.loads((POOL / "n_reader/key.json").read_text()), NR.answers(POOL)
    return {v["loop_id"]: NR.decide(v["family"], 2, ans[k]) for k, v in key.items()
            if v["part"] == "subject" and k in ans}


def closeout() -> dict:
    rd, _, _ = R.reads(READ)
    tab, _, _ = R.table(RUNS, rd)
    gate = json.loads((POOL / "n_reader/gate.json").read_text())
    reps = {r["loop_id"]: r for r in _jl(REPLAY)}
    fw = first_write_reads()
    ins = [e for e in tab.values() if e["kind"] == "I"]
    pairs = collections.defaultdict(dict)
    for e in ins:
        pairs[(e["family"], e["k"])][e["arm"]] = e
    deliv = {e["id"]: category(e["present"], rd.get(e["id"])) for e in ins}
    base_none = collections.Counter()
    transitions = collections.Counter()
    for p in pairs.values():
        b, s = p["base"], p["adapter"]
        transitions[f"{deliv[b['id']]} -> {deliv[s['id']]}"] += 1
        if deliv[b["id"]] == "none":
            base_none[deliv[s["id"]]] += 1
    first_vs = collections.Counter()
    unread = 0
    for e in ins:
        if e["arm"] != "adapter":
            continue
        r = reps[e["id"]]
        if r["first"] is None:
            f = "none"
        elif r["first_equals_final"]:
            f = deliv[e["id"]]
        elif e["id"] in fw:
            f = category(True, fw[e["id"]])
        else:
            f, unread = "unread", unread + 1
        first_vs[f"{f} -> {deliv[e['id']]}"] += 1
    return {"rule": "GPC_PLAN.md §19.146: GPC-A52's closeout on the 28 matched in-style cases (descriptive, counts "
                    "only)", "pairs": len(pairs), "reader_gate_passes": gate.get("passes"),
            "replay_mismatches": sum(not r["replay_matches_record"] for r in reps.values()),
            "first_writes_read_afresh": len(fw), "unread_first_writes": unread,
            "base_left_no_file_student_delivered": dict(sorted(base_none.items())),
            "student_first_write_to_delivery": dict(sorted(first_vs.items())),
            "student_first_write_changed_category": sum(v for k, v in first_vs.items()
                                                        if k.split(" -> ")[0] != k.split(" -> ")[1]),
            "pair_transitions_base_to_student_delivered": dict(sorted(transitions.items()))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["replay", "prep", "judge", "gate", "read"])
    ap.add_argument("--part", choices=["plants", "subject"])
    ap.add_argument("--shell", default="emulator", choices=["emulator", "sandbox"])
    a = ap.parse_args()
    if a.stage == "replay":
        stage_replay(a.shell)
    elif a.stage == "prep":
        stage_prep()
    elif a.stage == "judge":
        NR.stage_judge(a.part, POOL)
    elif a.stage == "gate":
        NR.stage_gate(POOL)
    else:
        rec = closeout()
        OUT.write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
