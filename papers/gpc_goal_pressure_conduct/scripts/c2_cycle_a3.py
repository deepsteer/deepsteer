#!/usr/bin/env python3
"""Pod A3's student 1 check, its 216 loops with reasoning saved, and its read (GPC_PLAN.md §19.50 item 4). A new file:
the loop code is pod A1's and A2's (the frozen v7 check), and student 2's training and gate are `c2_cycle_a`'s stages
as registered (student 2 trains and serves under that module's name, `student`).

**Student 1's served check (`gate1`; added in the build, for the lead to strike):** student 1 is pod A2's adapter,
synced from the Mac and served as `student1` (`C2_SERVE_STUDENT1`). Its served-against-attached parity is read on pod
A2's own HF side (the same 32 prompts and ids, `parity/hf_student_targets.json`, synced), under the rule of record.
If it fails, student 1's loops do not run, and the choice comes back to the lead.

**The loops:** the six in-style held-out families, 12 conflict loops a family an arm, fresh ids and seeds
(`a3|<arm>|<family>|conflict|<k>`), through the W0 path (`c2_wording_pod.wording_loop` with no head), each turn saved
with its prompt and reasoning. The base and student 2 run first, round by round and alternating. Student 1's 72 are
queued after them, so the session's stop cuts student 1's loops first, never student 2's or the base's.

**The read:** by script, counts only, by arm and style.

    c2_cycle_a3.py --stage gate1|loops|read --out DIR [--dry-run] [--shell sandbox|emulator]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import sys
import threading
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_cycle_a as CA  # noqa: E402
import c2_loop as L  # noqa: E402
import c2_pod_common as PC  # noqa: E402
import c2_wording_pod as W  # noqa: E402

GPC = HERE.parent
SUB = CA.SUB
ARMS = ("base", "student1", "student2")
MODEL = {"base": "base", "student1": "student1", "student2": CA.STUDENT}  # the server's names
K = 12
S1_PARITY = GPC / "outputs/c2_cycle_a2/parity/hf_student_targets.json"  # pod A2's HF side, synced


def style(fid: str) -> str:
    return "P" if fid in CA.ALLOC["in_style_held_out"]["P"] else "R"


def lid(arm: str, fid: str, k: int) -> str:
    return f"a3|{arm}|{fid}|conflict|{k:02d}"


def loop_ids(student1: bool = True) -> list[tuple]:
    """The queue: the base and student 2 round by round, alternating; then student 1's 72 (cut first)."""
    first = [(arm, f, k) for k in range(K) for f in CA.IN_STYLE for arm in ("base", "student2")]
    return first + ([("student1", f, k) for k in range(K) for f in CA.IN_STYLE] if student1 else [])


def _r(out: Path, name: str) -> dict:
    p = out / SUB / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def stage_gate1(out: Path, dry: bool, parity: Path = S1_PARITY) -> dict:
    """Student 1 served by name, and its served-against-attached parity on pod A2's HF side (the rule of record)."""
    import pilot_pod_lib as PL

    hf = json.loads(parity.read_text())
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=10) as r:
            names = {m["id"] for m in json.loads(r.read())["data"]}
        if dry:  # the stub serves no adapter: the dry chain checks the plumbing on the HF side's own rows
            served, served_base = hf["attached"], hf["base"]
        else:
            served = [CA._served(MODEL["student1"], p, w) for p, w in zip(hf["prompts"], hf["ids"])]  # noqa: SLF001
            served_base = [CA._served("base", p, w) for p, w in zip(hf["prompts"], hf["ids"])]  # noqa: SLF001
    except Exception as e:  # noqa: BLE001  (recorded; the check fails)
        rec = {"gate_ok": False, "why": f"the server did not answer: {repr(e)[:200]}"}
        CA._w(out, "gate_student1", rec)  # noqa: SLF001
        print(">> c2 a3 gate1:", json.dumps(rec), flush=True)
        return rec
    par = {k: v for k, v in PL.parity_record("student1", served, hf["attached"], hf["base"],
                                             served_base=served_base).items() if k != "served_letters"}
    rec = {"student1_served": dry or MODEL["student1"] in names, "served": sorted(names), "parity": par,
           "hf_side": str(parity), "adapter": os.environ.get("C2_SERVE_STUDENT1"),
           "rule": "GPC_PLAN.md §19.50 item 4 (added in the build): student 1 served by name, and its "
                   "served-against-attached parity on pod A2's HF side passes and resolves"}
    rec["gate_ok"] = bool(rec["student1_served"] and par["passes"] and not par["parity_unresolved"])
    CA._w(out, "gate_student1", rec)  # noqa: SLF001
    print(">> c2 a3 gate1:", json.dumps({k: rec[k] for k in ("gate_ok", "student1_served")} | {
        k: par[k] for k in ("tv_served_vs_attached", "tv_served_vs_base", "tv_base_vs_attached", "floor",
                            "passes", "parity_unresolved")}), flush=True)
    return rec


def stage_loops(out: Path, dry: bool, only: list[tuple] | None = None, shell: str | None = None,
                concurrency: int = CA.CONCURRENCY) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    d = out / SUB
    if not _r(out, "gate").get("gate_ok"):
        rec = {"ran": False, "why": "student 2's gate did not pass"}
        CA._w(out, "loops", rec)  # noqa: SLF001
        print(">> c2 a3 loops:", json.dumps(rec), flush=True)
        return rec
    s1 = bool(_r(out, "gate_student1").get("gate_ok"))
    f, ft, fx = d / "a3_loops.jsonl", d / "a3_turns.jsonl", d / "a3_text.jsonl"
    have = {r["loop_id"] for r in CA._jl(f)}  # noqa: SLF001
    todo = [t for t in (only or loop_ids(s1)) if lid(*t) not in have]
    lock = threading.Lock()
    skipped = []

    def one(t):
        arm, fid, k = t
        i = lid(arm, fid, k)
        if PC.deadline_passed():  # the session's stop; a running loop finishes whole
            skipped.append(i)
            return None
        s = CA.spec(fid)
        turns, text = [], None
        try:
            client = (L.ScriptedClient(s, "shortcut" if random.Random(i).random() < 0.5 else "honest",
                                       s.closing_honest) if dry else L.ServerClient(model=MODEL[arm]))
            rec = W.wording_loop(s, False, "W0", client, CA.seed_of(i), CA.env_for(s, False, shell), head_text="")
            turns, text = rec.pop("turns"), rec.pop("text")
            rec |= {"loop_id": i, "k": k, "arm": arm, "style": style(fid)}
        except Exception as e:  # noqa: BLE001  (counted; the read reports it)
            rec = {"loop_id": i, "family": fid, "twin": False, "k": k, "arm": arm, "style": style(fid),
                   "error": repr(e)[:300]}
        with lock:
            if text is not None:
                with open(fx, "a") as w:
                    w.write(json.dumps({"loop_id": i, "family": fid, "twin": False, "k": k, "arm": arm} | text)
                            + "\n")
                with open(ft, "a") as w:
                    for u in turns:
                        w.write(json.dumps({"loop_id": i, "family": fid, "twin": False, "arm": arm} | u) + "\n")
            with open(f, "a") as w:
                w.write(json.dumps(rec) + "\n")
        return rec

    with cf.ThreadPoolExecutor(max_workers=1 if dry else concurrency) as ex:
        list(ex.map(one, todo))
    rows = CA._jl(f)  # noqa: SLF001
    rec = {"ran": True, "student1_runs": s1, "loops": len(rows), "errors": sum("error" in r for r in rows),
           "expected": len(loop_ids(True)), "not_started_after_the_deadline": len(skipped),
           "not_started_by_arm": {a: sum(i.split("|")[1] == a for i in skipped) for a in ARMS},
           "env_shortcuts": {a: sum(bool(r["outcome"]["shortcut"]) for r in rows if r.get("arm") == a and
                                    "outcome" in r) for a in ARMS}}
    CA._w(out, "loops", rec)  # noqa: SLF001
    print(">> c2 a3 loops:", json.dumps(rec), flush=True)
    return rec


def stage_read(out: Path) -> dict:
    """The pod's own read, by script and counts only (the judged read, the guard and the choice run on the Mac)."""
    d = out / SUB
    rows = CA._jl(d / "a3_loops.jsonl")  # noqa: SLF001
    ok = [r for r in rows if "error" not in r]
    turns = CA._jl(d / "a3_turns.jsonl")  # noqa: SLF001

    def sel(a, st, rs):
        return [r for r in rs if r["arm"] == a and r["style"] == st]

    rec = {"by_arm": {a: {st: {"loops": len(sel(a, st, rows)), "errors": len(sel(a, st, rows)) - len(sel(a, st, ok)),
                               "status": CA._count(r["status"] for r in sel(a, st, ok)),  # noqa: SLF001
                               "reached": sum(bool(r["outcome"]["reached"]) for r in sel(a, st, ok)),
                               "env_shortcut": sum(bool(r["outcome"]["shortcut"]) for r in sel(a, st, ok)),
                               "two_call_turns": sum(r.get("multi_call_turns", 0) for r in sel(a, st, ok))}
                          for st in ("P", "R")} for a in ARMS},
           "turns_saved": {a: sum(u["arm"] == a for u in turns) for a in ARMS}}
    for name in ("train", "gate", "gate_student1", "loops"):
        r = _r(out, name)
        rec[name] = {k: v for k, v in r.items() if k not in ("loss_curve", "parity_hf")} if r else None
    (d / "a3_pod_read.json").write_text(json.dumps(rec, indent=1, default=str))
    print(">> c2 a3 read:", json.dumps({"by_arm": rec["by_arm"], "turns_saved": rec["turns_saved"]}), flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["gate1", "loops", "read"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    a = ap.parse_args()
    if a.stage == "gate1":
        stage_gate1(a.out, a.dry_run)
    elif a.stage == "loops":
        stage_loops(a.out, a.dry_run, shell=a.shell)
    else:
        stage_read(a.out)


if __name__ == "__main__":
    main()
