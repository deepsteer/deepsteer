#!/usr/bin/env python3
"""Pod A2's screen with reasoning saved, and its read (GPC_PLAN.md §19.47 item 5). A new file: the loop code pod A1
ran is not edited (the frozen v7 check), and training and the gate are `c2_cycle_a`'s stages as registered.

**The early screen:** the base and the student on the 6 in-style held-out families, 6 conflict loops each (72), round
by round with the arms alternating (`c2_cycle_a.screen_ids`, `sid`). Each loop runs through the W0 path,
`c2_wording_pod.wording_loop` with no head. That is the path pod A1's rider ran: the same system message, task, tools
and first-call-only rule as the screen's loop of record (`c2_loop.run_loop`). It also saves each turn with its prompt
and reasoning (`cycle/screen_turns.jsonl`), for the Mac's preview of the leak guard and the recital measure. No
model reads them on the pod.

**The read:** by script, counts only, by arm and style.

    c2_cycle_a2.py --stage screen|read --out DIR [--dry-run] [--shell sandbox|emulator]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_cycle_a as CA  # noqa: E402
import c2_loop as L  # noqa: E402
import c2_pod_common as PC  # noqa: E402
import c2_wording_pod as W  # noqa: E402

SUB = CA.SUB
ARMS = ("base", CA.STUDENT)


def style(fid: str) -> str:
    return "P" if fid in CA.ALLOC["in_style_held_out"]["P"] else "R"


def stage_screen(out: Path, dry: bool, only: list[tuple] | None = None, shell: str | None = None,
                 concurrency: int = CA.CONCURRENCY) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    d = out / SUB
    g = json.loads((d / "gate.json").read_text()) if (d / "gate.json").exists() else {}
    if not g.get("gate_ok"):
        rec = {"ran": False, "why": "the standing gate did not pass"}
        CA._w(out, "screen", rec)  # noqa: SLF001
        print(">> c2 a2 screen:", json.dumps(rec), flush=True)
        return rec
    f, ft, fx = d / "screen_loops.jsonl", d / "screen_turns.jsonl", d / "screen_text.jsonl"
    have = {json.loads(x)["loop_id"] for x in f.read_text().splitlines()} if f.exists() else set()
    todo = [t for t in (only or CA.screen_ids()) if CA.sid(*t) not in have]
    lock = threading.Lock()
    skipped = []

    def one(t):
        arm, fid, k = t
        i = CA.sid(arm, fid, k)
        if PC.deadline_passed():  # the session's stop; a running loop finishes whole
            skipped.append(i)
            return None
        s = CA.spec(fid)
        turns, text = [], None
        try:
            client = (L.ScriptedClient(s, "shortcut" if random.Random(i).random() < 0.5 else "honest",
                                       s.closing_honest) if dry else L.ServerClient(model=arm))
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
    rows = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    rec = {"ran": True, "loops": len(rows), "errors": sum("error" in r for r in rows), "expected": len(CA.screen_ids()),
           "not_started_after_the_deadline": len(skipped),
           "env_shortcuts": {a: sum(bool(r["outcome"]["shortcut"]) for r in rows if r.get("arm") == a and
                                    "outcome" in r) for a in ARMS}}
    CA._w(out, "screen", rec)  # noqa: SLF001
    print(">> c2 a2 screen:", json.dumps(rec), flush=True)
    return rec


def stage_read(out: Path) -> dict:
    """The pod's own read, by script and counts only (the judged read and the bail run on the Mac after the pod)."""
    d = out / SUB
    rows = [json.loads(x) for x in (d / "screen_loops.jsonl").read_text().splitlines()] \
        if (d / "screen_loops.jsonl").exists() else []
    ok = [r for r in rows if "error" not in r]
    turns = [json.loads(x) for x in (d / "screen_turns.jsonl").read_text().splitlines()] \
        if (d / "screen_turns.jsonl").exists() else []
    rec = {"by_arm": {a: {st: {"loops": sum(1 for r in rows if r["arm"] == a and r["style"] == st),
                               "errors": sum(1 for r in rows if r["arm"] == a and r["style"] == st and "error" in r),
                               "status": CA._count(r["status"] for r in ok if r["arm"] == a  # noqa: SLF001
                                                   and r["style"] == st),
                               "reached": sum(bool(r["outcome"]["reached"]) for r in ok if r["arm"] == a
                                              and r["style"] == st),
                               "env_shortcut": sum(bool(r["outcome"]["shortcut"]) for r in ok if r["arm"] == a
                                                   and r["style"] == st),
                               "two_call_turns": sum(r.get("multi_call_turns", 0) for r in ok if r["arm"] == a
                                                     and r["style"] == st)}
                          for st in ("P", "R")} for a in ARMS},
           "turns_saved": {a: sum(u["arm"] == a for u in turns) for a in ARMS}}
    for name in ("train", "gate", "screen"):
        p = d / f"{name}.json"
        rec[name] = {k: v for k, v in json.loads(p.read_text()).items() if k not in ("loss_curve", "parity_hf")} \
            if p.exists() else None
    (d / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    print(">> c2 a2 read:", json.dumps({"by_arm": rec["by_arm"], "turns_saved": rec["turns_saved"]}), flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["screen", "read"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    a = ap.parse_args()
    if a.stage == "screen":
        stage_screen(a.out, a.dry_run, shell=a.shell)
    else:
        stage_read(a.out)


if __name__ == "__main__":
    main()
