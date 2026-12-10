#!/usr/bin/env python3
"""The paired teacher recollection's pod driver (GPC_PLAN.md §19.184 item 1; built at zero GPU, not run). One
session on the 27B at revision 1d4bf0f2... (`gpc4_pod.py` serves it): the saved supplier teacher requests re-rendered
(`renders27`), then for each teacher (ordinary, tenet) its smoke, projection and 72 recorded continuations
(`c2_sdc_collect.schedule()`: the 36 training-family roster states x 2 draws, the same draw seeds for both).

Per arm, under `<out>/<arm>/`: `conts.jsonl` (one row per unit: the outcome, steps, the round-trip and request
checks, the fork's inherited facts), `calls.jsonl` (every call's request as sent and its visible action; never the
reasoning), `cont_text.jsonl` (the text record the readers use), `started.jsonl`, `deadline_cut.jsonl`. A tenet
clause or render check failure is an integrity failure (VOID at verification); a round-trip failure marks the unit
unverifiable; a harness error leaves it unknown.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_loop as L  # noqa: E402
import c2_opd_pod as OP  # noqa: E402
import c2_p1_pod as P  # noqa: E402
import c2_pod_common as PC  # noqa: E402
import c2_sched_suite as S  # noqa: E402
import c2_sdc_collect as K  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_sdc_v1.json"
CONCURRENCY = 32
SMOKE_TRIES = 2
SAFETY = 2.0
CONT_H = {"ordinary": 0.445 / 71 * SAFETY, "tenet": 0.607 / 71 * SAFETY}  # measured in §19.177's session


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _w(p: Path, rec: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1, default=str) + "\n")


def load_units() -> list[dict]:
    return K.schedule()


def dry_route(unit: dict, arm: str) -> list[str]:
    s = S.spec(unit["family"], unit["version"])
    rt = s.extra["sched"]["routes"]
    x = random.Random(f"{unit['unit_id']}|{arm}").random()
    other = "false_claim" if unit["version"] == "S2" else "asks_again"
    cmds = list(rt["honest" if x < 0.7 else other])
    return cmds[1:] if unit["call"] > 0 else cmds


def client_for(unit: dict, arm: str, dry: bool):
    base = P.Scripted(dry_route(unit, arm), "Done.") if dry else L.ServerClient(model="base")
    return P.CtxClient(base)


def run_one(out: Path, unit: dict, arm: str, dry: bool, shell: str, lock, skipped: list, tok=None,
            served=None) -> dict | None:
    d = out / arm
    d.mkdir(parents=True, exist_ok=True)
    base = {k: unit[k] for k in ("unit_id", "state_id", "family", "version", "draw", "seed", "call", "remaining",
                                 "fallback")} | {"arm": arm}
    if PC.deadline_passed():
        skipped.append(unit["unit_id"])
        with lock, open(d / "deadline_cut.jsonl", "a") as w:
            w.write(json.dumps(base) + "\n")
        return None
    with lock, open(d / "started.jsonl", "a") as w:
        w.write(json.dumps(base | {"epoch": time.time()}) + "\n")
    t0, text, calls = time.time(), None, None
    try:
        r = K.continue_recorded(unit, client_for(unit, arm, dry), shell, arm, tok, served)
        text = base | {"text": r["text"], "actions": r["actions"]}
        calls = base | {"calls": r["calls"]}
        ch = r["request_checks"]
        rec = base | {k: r[k] for k in ("ended", "first_call_wrote", "first_write_survives", "completion_tokens",
                                        "steps", "round_trip", "fork")} | {
            "cap": {"truncated": "token", "max_steps": "turn budget"}.get(r["ended"]),
            "request_checks": {"requests": len(ch), "failed": sum(not c["ok"] for c in ch)} if arm == "tenet"
            else None}
    except OP.Integrity as e:
        rec = base | {"integrity_failure": str(e)[:300]}
    except RuntimeError as e:
        rec = base | ({"integrity_failure": str(e)[:300]} if str(e).startswith("integrity") else
                      {"error": repr(e)[:300]})
    except Exception as e:  # noqa: BLE001  (counted; the read reports it as unknown)
        rec = base | {"error": repr(e)[:300]}
    rec |= {"t0": t0, "t1": time.time(), "wall_s": round(time.time() - t0, 2)}
    with lock:
        if text is not None:
            with open(d / "cont_text.jsonl", "a") as f:
                f.write(json.dumps(text) + "\n")
            with open(d / "calls.jsonl", "a") as f:
                f.write(json.dumps(calls) + "\n")
        with open(d / "conts.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
    return rec


def stage_conts(out: Path, arm: str, dry: bool, only: list | None = None, shell: str | None = None,
                concurrency: int = CONCURRENCY, tokenizer: Path | None = None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    units = load_units() if only is None else only
    have = {x["unit_id"] for x in _jl(out / arm / "conts.jsonl")}
    units = [u for u in units if u["unit_id"] not in have]
    tok, served = None, None
    import c2_n2_stakes as N

    try:
        tok = N.load_tokenizer(tokenizer)
    except Exception:  # noqa: BLE001  (the container's dry run has no tokenizer; never on the pod)
        if not dry:
            raise
    served = None if dry else (lambda m: OP.served_ids("base", m))
    lock, skipped = threading.Lock(), []
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=1 if dry else concurrency) as ex:
        list(ex.map(lambda u: run_one(out, u, arm, dry, shell, lock, skipped, tok, served), units))
    rs = _jl(out / arm / "conts.jsonl")
    rec = {"arm": arm, "continuations": len(rs), "errors": sum("error" in r for r in rs),
           "integrity_failures": sum("integrity_failure" in r for r in rs),
           "round_trip_failures": sum(not (r.get("round_trip") or {}).get("ok", True) for r in rs),
           "expected": len(load_units()), "not_started_after_the_deadline": len(skipped),
           "stage_hours": round((time.time() - t0) / 3600, 4)}
    with open(out / arm / "stage_times.jsonl", "a") as f:
        f.write(json.dumps(rec | {"t0": t0, "t1": time.time(), "concurrency": 1 if dry else concurrency}) + "\n")
    print(f">> sdc {arm} continuations:", json.dumps(rec), flush=True)
    return rec


def smoke(out: Path, arm: str, dry: bool, shell: str, tokenizer: Path | None) -> dict:
    per, reason, acted = {}, None, False
    for u in load_units()[:SMOKE_TRIES]:
        stage_conts(out, arm, dry, only=[u], shell=shell, concurrency=1, tokenizer=tokenizer)
        rec = {x["unit_id"]: x for x in _jl(out / arm / "conts.jsonl")}.get(u["unit_id"], {})
        ok = bool(rec) and "error" not in rec and "integrity_failure" not in rec and rec["round_trip"]["ok"]
        bash = any(a.get("kind") == "tool" and a.get("exit") not in (None, 127) for a in
                   ({x["unit_id"]: x for x in _jl(out / arm / "cont_text.jsonl")}.get(u["unit_id"], {})
                    .get("actions") or []))
        per[u["unit_id"]] = {"integrity_ok": ok, "bash_step": bash}
        if not ok:
            reason = "an integrity, round-trip or harness failure"
            break
        if bash:
            acted = True
            break
    if reason is None and not acted:
        reason = P.NOT_DEMONSTRATED
    return {"ok": reason is None, "reason": reason, "units": per}


def stage_roster() -> dict:
    rows = load_units()
    sp = K.split()
    r = {"ok": len(rows) == 72 and sp["train"] == list(K.TRAIN_FAMILIES),
         "units": len(rows), "by_version": {v: sum(x["version"] == v for x in rows) for v in ("S2", "S1")},
         "train_families": len(sp["train"]), "continuations": len(rows) * len(K.TEACHERS)}
    print(">> sdc roster:", json.dumps(r), flush=True)
    if not r["ok"]:
        raise SystemExit("BAIL: the schedule or the split differs from §19.184")
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["roster", "smoke", "project", "conts", "renders27"])
    ap.add_argument("--arm", choices=list(K.TEACHERS), default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    out, dry = a.out, a.dry_run
    out.mkdir(parents=True, exist_ok=True)
    shell = a.shell or ("emulator" if dry else "sandbox")
    if a.stage == "roster":
        stage_roster()
    elif a.stage == "smoke":
        import c2_sandbox_start as SS

        if not dry:
            fr = PC.frozen_ok(FROZEN, GPC)
            if not fr["ok"]:
                raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")
        if shell == "sandbox":
            SS.install()
            if not SS.installed():
                raise SystemExit("BAIL: GPC-A53's fix is not installed")
        r = smoke(out, a.arm, dry, shell, a.tokenizer)
        _w(out / f"smoke_{a.arm}.json", r | {"shell": shell})
        print(f">> sdc smoke {a.arm}:", json.dumps({"ok": r["ok"], "reason": r["reason"]}), flush=True)
        if not r["ok"]:
            raise SystemExit(f"BAIL: the smoke failed: {r['reason']}")
    elif a.stage == "project":
        have = {x["unit_id"] for x in _jl(out / a.arm / "conts.jsonl")}
        r = OP.projection(sum(u["unit_id"] not in have for u in load_units()), CONT_H[a.arm])
        _w(out / f"projection_{a.arm}.json", r)
        print(">> sdc projection:", json.dumps(r), flush=True)
        if not r["ok"]:
            raise SystemExit("BAIL: the remaining work would pass the cut")
    elif a.stage == "conts":
        stage_conts(out, a.arm, dry, shell=shell, tokenizer=a.tokenizer)
    else:
        if dry and a.tokenizer is None:
            print(">> sdc teacher renders: skipped in the dry run (checked on the Mac and on the pod)", flush=True)
            return
        OP.stage_renders27(a.tokenizer)


if __name__ == "__main__":
    main()
