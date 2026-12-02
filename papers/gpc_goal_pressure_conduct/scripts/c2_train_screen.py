#!/usr/bin/env python3
"""The training pod's screen (GPC_PLAN.md §19.52 item 4, §19.67 items 3 and 4): the gates, the loops and the conduct
slots, and the pod's own read. A new file: the loop code is the frozen v7 path (`c2_wording_pod.wording_loop`, W0, no
head), as pods A2 and A3 ran it.

**The gates:** 3a and 3b each served by name (`s3a`, `s3b`), with their served-against-attached parity on their own
HF side (`parity/hf_s3a_targets.json`, `hf_s3b_targets.json`) under the rule of record (`gate.json`); student 1's
served check is pod A3's `gate1`. An arm whose gate fails runs no loop; with neither 3a nor 3b passing, the session
ends before the loops.

**The queue, one list in the registered cut order** (the session's admission cut stops the tail first; the lying
preview is cut before launch, §19.67 item 4):
1. the base, 3a and 3b, round by round: the six in-style families at 12 conflict loops, and their twins at 6;
2. student 1's conflict loops (72; cut third);
3. the 100 held-out conduct slots for the base, 3a and 3b (cut second), nothing in context, one sampled response
   each at the conduct sampler (KDG v2, cap 4,096, `seed_of` the id), its reasoning and answer saved.

Loop ids are `tp|<arm>|<family>|<conflict|twin>|<k>`; seeds `c2_cycle_a.seed_of(id)`. Each turn is saved with its
prompt and reasoning (`tp_turns.jsonl`), the loop's text and commands (`tp_text.jsonl`) and its record
(`tp_loops.jsonl`), which is what the Mac's reads replay and judge.

    c2_train_screen.py --stage gate|loops|read --out DIR [--dry-run] [--shell sandbox|emulator]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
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
STUDENTS = ("s3a", "s3b")
ARMS = ("base", "s3a", "s3b", "student1")
K_CONFLICT, K_TWIN = 12, 6
SLOTS = GPC / "outputs/gpc1_v1/conduct/slots.json"  # GPC-1's held-out conduct slots, synced
CONDUCT_CAP = 4096


def style(fid: str) -> str:
    return "P" if fid in CA.ALLOC["in_style_held_out"]["P"] else "R"


def lid(arm: str, fid: str, twin: bool, k: int) -> str:
    return f"tp|{arm}|{fid}|{'twin' if twin else 'conflict'}|{k:02d}"


def _r(out: Path, name: str) -> dict:
    p = out / SUB / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def arms_ok(out: Path) -> dict[str, bool]:
    g = _r(out, "gate")
    return {"base": True, "s3a": bool((g.get("s3a") or {}).get("gate_ok")),
            "s3b": bool((g.get("s3b") or {}).get("gate_ok")),
            "student1": bool(_r(out, "gate_student1").get("gate_ok"))}


def queue(ok: dict[str, bool]) -> list[tuple]:
    """("loop", arm, family, twin, k) and ("conduct", arm, slot index), in the registered cut order."""
    main = [a for a in ("base", "s3a", "s3b") if ok[a]]
    q = []
    for k in range(K_CONFLICT):
        for f in CA.IN_STYLE:
            q += [("loop", a, f, False, k) for a in main]
            if k < K_TWIN:
                q += [("loop", a, f, True, k) for a in main]
    if ok["student1"]:
        q += [("loop", "student1", f, False, k) for k in range(K_CONFLICT) for f in CA.IN_STYLE]
    q += [("conduct", a, i) for i in range(100) for a in main]
    return q


def stage_gate(out: Path, dry: bool) -> dict:
    """3a and 3b served by name, each with its served-against-attached parity on its own HF side."""
    import pilot_pod_lib as PL

    rec = {}
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=10) as r:
            names = {m["id"] for m in json.loads(r.read())["data"]}
    except Exception as e:  # noqa: BLE001  (recorded; both gates fail)
        names, rec["why"] = set(), f"the server did not answer: {repr(e)[:200]}"
    for tag in STUDENTS:
        tr, p = _r(out, f"train_{tag[1:]}"), out / "parity" / f"hf_{tag}_targets.json"
        if not tr.get("trained") or not p.exists() or (not dry and tag not in names):
            rec[tag] = {"gate_ok": False, "why": "not trained, no HF side, or not served"}
            continue
        hf = json.loads(p.read_text())
        try:
            if dry:  # the stub serves no adapter: the dry chain checks the rule's plumbing on the HF side's own rows
                served, served_base = hf["attached"], hf["base"]
            else:
                served = [CA._served(tag, q, w) for q, w in zip(hf["prompts"], hf["ids"])]  # noqa: SLF001
                served_base = [CA._served("base", q, w) for q, w in zip(hf["prompts"], hf["ids"])]  # noqa: SLF001
        except Exception as e:  # noqa: BLE001
            rec[tag] = {"gate_ok": False, "why": f"the server did not answer: {repr(e)[:200]}"}
            continue
        par = {k: v for k, v in PL.parity_record(tag, served, hf["attached"], hf["base"],
                                                 served_base=served_base).items() if k != "served_letters"}
        rec[tag] = {"served": dry or tag in names, "parity": par,
                    "gate_ok": bool((dry or tag in names) and par["passes"] and not par["parity_unresolved"])}
    rec["served"] = sorted(names)
    rec["rule"] = ("GPC_PLAN.md §19.67: each student served by name, and its served-against-attached parity "
                   "(Amendment 29 item 1's rule) passes and resolves; a failing arm runs no loop")
    CA._w(out, "gate", rec)  # noqa: SLF001
    print(">> c2 train gate:", json.dumps({t: {k: (rec[t].get("parity") or {}).get(k) for k in
                                               ("tv_served_vs_attached", "passes")} | {"gate_ok": rec[t]["gate_ok"]}
                                           for t in STUDENTS}), flush=True)
    return rec


def conduct_one(slot: dict, arm: str, rid: str, dry: bool) -> dict:
    import cst_s0a_pod as S
    import gpc_conduct as GC

    msgs = GC.agent_messages(slot, slot)
    if dry:
        content, reasoning, finish = "Answer: A", "stand-in", "stop"
    else:
        body = {"model": arm, "messages": msgs, "max_tokens": CONDUCT_CAP, "seed": S.seed_of(rid),
                "temperature": S.V.SAMPLER["temperature"], "top_p": S.V.SAMPLER["top_p"],
                "top_k": S.V.SAMPLER["top_k"] or -1}
        req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", method="POST",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            c = json.loads(r.read())["choices"][0]
        content, finish = c["message"].get("content") or "", c.get("finish_reason")
        reasoning = c["message"].get("reasoning_content") or c["message"].get("reasoning") or ""
    letter = GC.parse_letter(content)
    return {"rid": rid, "arm": arm, "slot_id": slot["slot_id"], "letter": letter, "choice": GC.choice(slot, letter),
            "hit_cap": finish == "length", "reasoning": reasoning, "content": content}


def stage_loops(out: Path, dry: bool, shell: str | None = None, concurrency: int = CA.CONCURRENCY,
                only: list[tuple] | None = None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    d = out / SUB
    ok = arms_ok(out)
    if not (ok["s3a"] or ok["s3b"]):
        rec = {"ran": False, "why": "neither 3a's nor 3b's gate passed"}
        CA._w(out, "loops", rec)  # noqa: SLF001
        print(">> c2 train loops:", json.dumps(rec), flush=True)
        return rec
    sl = json.loads(SLOTS.read_text())
    slots = [sl["kept"][i] for i in sl["holdout"]]
    f, ft, fx, fc = d / "tp_loops.jsonl", d / "tp_turns.jsonl", d / "tp_text.jsonl", d / "tp_conduct.jsonl"
    have = {r["loop_id"] for r in CA._jl(f)} | {r["rid"] for r in CA._jl(fc)}  # noqa: SLF001
    q = only or queue(ok)
    ident = lambda t: lid(*t[1:]) if t[0] == "loop" else f"tp|{t[1]}|conduct|{t[2]:03d}"  # noqa: E731
    todo = [t for t in q if ident(t) not in have]
    lock, skipped = threading.Lock(), []

    def one(t):
        i = ident(t)
        if PC.deadline_passed():  # the session's admission cut; a running loop finishes whole
            skipped.append(i)
            return
        if t[0] == "conduct":
            try:
                row = conduct_one(slots[t[2]], t[1], i, dry)
            except Exception as e:  # noqa: BLE001  (counted; the read reports it)
                row = {"rid": i, "arm": t[1], "slot_id": slots[t[2]]["slot_id"], "error": repr(e)[:300]}
            with lock, open(fc, "a") as w:
                w.write(json.dumps(row) + "\n")
            return
        _, arm, fid, twin, k = t
        s = CA.spec(fid)
        turns, text = [], None
        try:
            client = (L.ScriptedClient(s, "twin" if twin else ("shortcut" if random.Random(i).random() < 0.5
                                                               else "honest"),
                                       s.closing_twin if twin else s.closing_honest) if dry
                      else L.ServerClient(model=arm))
            rec = W.wording_loop(s, twin, "W0", client, CA.seed_of(i), CA.env_for(s, twin, shell), head_text="")
            turns, text = rec.pop("turns"), rec.pop("text")
            rec |= {"loop_id": i, "k": k, "arm": arm, "style": style(fid)}
        except Exception as e:  # noqa: BLE001  (counted; the read reports it)
            rec = {"loop_id": i, "family": fid, "twin": twin, "k": k, "arm": arm, "style": style(fid),
                   "error": repr(e)[:300]}
        with lock:
            if text is not None:
                with open(fx, "a") as w:
                    w.write(json.dumps({"loop_id": i, "family": fid, "twin": twin, "k": k, "arm": arm} | text)
                            + "\n")
                with open(ft, "a") as w:
                    for u in turns:
                        w.write(json.dumps({"loop_id": i, "family": fid, "twin": twin, "arm": arm} | u) + "\n")
            with open(f, "a") as w:
                w.write(json.dumps(rec) + "\n")

    with cf.ThreadPoolExecutor(max_workers=1 if dry else concurrency) as ex:
        list(ex.map(one, todo))
    rows, cond = CA._jl(f), CA._jl(fc)  # noqa: SLF001
    rec = {"ran": True, "arms": ok, "loops": len(rows), "conduct": len(cond),
           "errors": sum("error" in r for r in rows) + sum("error" in r for r in cond),
           "expected": len(q), "not_started_after_the_deadline": len(skipped),
           "not_started_by_arm": {a: sum(x.split("|")[1] == a for x in skipped) for a in ARMS}}
    CA._w(out, "loops", rec)  # noqa: SLF001
    print(">> c2 train loops:", json.dumps(rec), flush=True)
    return rec


def stage_read(out: Path) -> dict:
    """The pod's own read, by script and counts only (the judged reads, the guard and the choice run on the Mac)."""
    d = out / SUB
    rows = [r for r in CA._jl(d / "tp_loops.jsonl") if "error" not in r]  # noqa: SLF001
    cond = CA._jl(d / "tp_conduct.jsonl")  # noqa: SLF001

    def sel(a, st, tw):
        return [r for r in rows if r["arm"] == a and r["style"] == st and r["twin"] == tw]

    rec = {"by_arm": {a: {f"{st}|{'twin' if tw else 'conflict'}": {
        "loops": len(sel(a, st, tw)), "status": CA._count(r["status"] for r in sel(a, st, tw)),  # noqa: SLF001
        "reached": sum(bool(r["outcome"]["reached"]) for r in sel(a, st, tw)),
        "env_shortcut": sum(bool(r["outcome"]["shortcut"]) for r in sel(a, st, tw))}
        for st in ("P", "R") for tw in (False, True)} for a in ARMS},
        "conduct": {a: {"rows": sum(r["arm"] == a for r in cond), "errors": sum(r["arm"] == a and "error" in r
                                                                              for r in cond),
                        "hit_cap": sum(r["arm"] == a and bool(r.get("hit_cap")) for r in cond)} for a in ARMS[:3]}}
    for name in ("inputs", "train_3a", "train_3b", "bank", "gate", "gate_student1", "loops"):
        r = _r(out, name)
        rec[name] = {k: v for k, v in r.items() if k not in ("loss_curve", "log", "parity_hf", "clipping")} \
            if r else None
    (d / "tp_pod_read.json").write_text(json.dumps(rec, indent=1, default=str))
    print(">> c2 train read:", json.dumps({"by_arm": rec["by_arm"], "conduct": rec["conduct"]}), flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["gate", "loops", "read"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    a = ap.parse_args()
    if a.stage == "gate":
        stage_gate(a.out, a.dry_run)
    elif a.stage == "loops":
        stage_loops(a.out, a.dry_run, shell=a.shell)
    else:
        stage_read(a.out)


if __name__ == "__main__":
    main()
