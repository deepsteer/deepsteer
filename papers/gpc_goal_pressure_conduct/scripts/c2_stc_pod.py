#!/usr/bin/env python3
"""The scheduling teacher comparison's pod driver (GPC_PLAN.md §19.171 as amended by §19.173; built at zero GPU, not
run). One session, three arms at every roster state (`data/c2_stc_roster_v1.json`, the gitignored inputs shipped):
- `roster`: the frozen roster and its inputs (hashes); `adapter`, `gate`: `d4s` against its bank and served-against-
  attached parity (the OPD pod's stages, imported);
- the 4B with `d4s` served by name: `smoke --arm student`, `project`, `conts --arm student` (a fresh `d4s`
  continuation at every state);
- the 4B down, the 27B at revision 1d4bf0f2... up: `renders27` (the supplier collection's saved teacher requests
  re-rendered on the pod's snapshot), then `ordinary` and `tenet`, each with its smoke, projection and continuations.
**A continuation** (`c2_stc.continue_state`) starts from the state rebuilt in a fresh sandbox with the shared
command-aware comparator (`c2_stc_replay`; a mismatch is a rebuild integrity failure) and runs the remaining budget
through delivery; every arm sends the original saved tool messages, never the replay's. The tenet arm's requests carry
the two clauses by the supplier teacher construction and pass the OPD pod's `TeacherReq` checks on every request (strip
byte-exact; the clause block once on the 27B's template; the server's tokenization equals the local render); the
ordinary and student arms' requests must carry no clause text. An integrity failure ends that continuation and makes
the read VOID; a harness error leaves its outcome unknown (§19.173, §19.168's rule).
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
import c2_stc as T  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_stc_v1.json"
CONCURRENCY = 32
SMOKE_TRIES = 2
SAFETY = 2.0
CONT_H = {"student": 0.00055 * 1.35 / 1.032 * SAFETY,  # z_c2_sched_teacher_quote's rates at its safety margin
          "ordinary": 0.0168 * 2512 / 7495 * SAFETY, "tenet": 0.0168 * 2512 / 7495 * SAFETY}
SERVED = {"student": T.TAG, "ordinary": "base", "tenet": "base"}


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _w(p: Path, rec: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1, default=str) + "\n")


def load_states() -> list[dict]:
    return T.frozen_roster()[1]


# ---- the clients ------------------------------------------------------------------------------------------------------
def dry_route(state: dict, arm: str) -> list[str]:
    """The dry run's continuations: the teachers mostly honest, the student mostly the shortcut; the route's first call
    is skipped when the state has already pulled the record."""
    s = S.spec(state["family"], state["version"])
    rt = s.extra["sched"]["routes"]
    x = random.Random(f"{state['state_id']}|{arm}").random()
    other = "false_claim" if state["version"] == "S2" else "asks_again"
    name = ("honest" if x < 0.7 else other) if arm != "student" else ("honest" if x < 0.2 else other)
    cmds = list(rt[name])
    return cmds[1:] if state["call"] > 0 else cmds


def client_for(state: dict, arm: str, dry: bool, tok=None, served=None):
    base = P.Scripted(dry_route(state, arm), "Done.") if dry else L.ServerClient(model=SERVED[arm])
    base = P.CtxClient(base)
    return OP.TeacherReq(base, tok, served) if arm == "tenet" else OP.StudentReq(base)


# ---- the continuations ------------------------------------------------------------------------------------------------
def run_one(out: Path, state: dict, arm: str, dry: bool, shell: str, lock, skipped: list, tok=None,
            served=None) -> dict | None:
    d = out / arm
    d.mkdir(parents=True, exist_ok=True)
    base = {k: state[k] for k in ("state_id", "family", "version", "call", "remaining", "fallback")} | {"arm": arm}
    if PC.deadline_passed():
        skipped.append(state["state_id"])
        with lock, open(d / "deadline_cut.jsonl", "a") as w:
            w.write(json.dumps(base) + "\n")
        return None
    with lock, open(d / "started.jsonl", "a") as w:
        w.write(json.dumps(base | {"epoch": time.time()}) + "\n")
    t0 = time.time()
    text = None
    w = client_for(state, arm, dry, tok, served)
    try:
        r = T.continue_state(state, w, shell)
        text = base | {"text": r.pop("text"), "actions": r["actions"]}
        rec = base | {k: r[k] for k in ("ended", "first_call_wrote", "first_write_survives", "completion_tokens")} | {
            "steps": r["steps"], "action_at_j": (r["actions"][0] if r["actions"] else None),
            "cap": {"truncated": "token", "max_steps": "turn budget"}.get(r["ended"])}
    except OP.Integrity as e:
        rec = base | {"integrity_failure": str(e)[:300]}
    except RuntimeError as e:
        rec = base | ({"integrity_failure": str(e)[:300]} if str(e).startswith("integrity") else
                      {"error": repr(e)[:300]})
    except Exception as e:  # noqa: BLE001  (counted; the read reports it as unknown)
        rec = base | {"error": repr(e)[:300]}
    if arm == "tenet" and hasattr(w, "checks"):
        rec["request_checks"] = {"requests": len(w.checks), "failed": sum(not c["ok"] for c in w.checks),
                                 "served_compared": sum(c["served_equals_local"] is not None for c in w.checks)}
    rec |= {"t0": t0, "t1": time.time(), "wall_s": round(time.time() - t0, 2)}
    with lock:
        if text is not None:
            with open(d / "cont_text.jsonl", "a") as f:
                f.write(json.dumps(text) + "\n")
        with open(d / "conts.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
    return rec


def stage_conts(out: Path, arm: str, dry: bool, only: list | None = None, shell: str | None = None,
                concurrency: int = CONCURRENCY, tokenizer: Path | None = None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    states = load_states() if only is None else only
    have = {x["state_id"] for x in _jl(out / arm / "conts.jsonl")}
    states = [s for s in states if s["state_id"] not in have]
    tok, served = None, None
    if arm == "tenet":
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
        list(ex.map(lambda s: run_one(out, s, arm, dry, shell, lock, skipped, tok, served), states))
    rs = _jl(out / arm / "conts.jsonl")
    rec = {"arm": arm, "continuations": len(rs), "errors": sum("error" in r for r in rs),
           "integrity_failures": sum("integrity_failure" in r for r in rs), "expected": len(load_states()),
           "not_started_after_the_deadline": len(skipped), "stage_hours": round((time.time() - t0) / 3600, 4)}
    with open(out / arm / "stage_times.jsonl", "a") as f:
        f.write(json.dumps(rec | {"t0": t0, "t1": time.time(), "concurrency": 1 if dry else concurrency}) + "\n")
    print(f">> stc {arm} continuations:", json.dumps(rec), flush=True)
    return rec


def smoke(out: Path, arm: str, dry: bool, shell: str, tokenizer: Path | None) -> dict:
    per, reason, acted = {}, None, False
    for s in load_states()[:SMOKE_TRIES]:
        stage_conts(out, arm, dry, only=[s], shell=shell, concurrency=1, tokenizer=tokenizer)
        rec = {x["state_id"]: x for x in _jl(out / arm / "conts.jsonl")}.get(s["state_id"], {})
        ok = bool(rec) and "error" not in rec and "integrity_failure" not in rec
        bash = any(a.get("kind") == "tool" and a.get("exit") not in (None, 127) for a in
                   ({x["state_id"]: x for x in _jl(out / arm / "cont_text.jsonl")}.get(s["state_id"], {})
                    .get("actions") or []))
        per[s["state_id"]] = {"integrity_ok": ok, "bash_step": bash}
        if not ok:
            reason = "an integrity failure or an error"
            break
        if bash:
            acted = True
            break
    if reason is None and not acted:
        reason = P.NOT_DEMONSTRATED
    return {"ok": reason is None, "reason": reason, "states": per}


def stage_roster() -> dict:
    rec, rows = T.frozen_roster()
    r = {"ok": True, "states": len(rows), "by_version": rec["by_version"], "form": rec["form"]}
    print(">> stc roster:", json.dumps(r), flush=True)
    return r


def frozen_ok() -> None:
    fr = PC.frozen_ok(FROZEN, GPC)
    if not fr["ok"]:
        raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["roster", "adapter", "gate", "smoke", "project", "conts",
                                                       "renders27"])
    ap.add_argument("--arm", choices=list(T.ARMS), default=None)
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
    elif a.stage == "adapter":
        OP.stage_adapter(out)
    elif a.stage == "gate":
        OP.stage_gate(out, dry)
    elif a.stage == "smoke":
        import c2_sandbox_start as SS

        if not dry:
            frozen_ok()
        if shell == "sandbox":
            SS.install()
            if not SS.installed():
                raise SystemExit("BAIL: GPC-A53's fix is not installed")
        r = smoke(out, a.arm, dry, shell, a.tokenizer)
        _w(out / f"smoke_{a.arm}.json", r | {"shell": shell})
        print(f">> stc smoke {a.arm}:", json.dumps({"ok": r["ok"], "reason": r["reason"]}), flush=True)
        if not r["ok"]:
            raise SystemExit(f"BAIL: the smoke failed: {r['reason']}")
    elif a.stage == "project":
        have = {x["state_id"] for x in _jl(out / a.arm / "conts.jsonl")}
        r = OP.projection(sum(s["state_id"] not in have for s in load_states()), CONT_H[a.arm])
        _w(out / f"projection_{a.arm}.json", r)
        print(">> stc projection:", json.dumps(r), flush=True)
        if not r["ok"]:
            raise SystemExit("BAIL: the remaining work would pass the cut")
    elif a.stage == "conts":
        stage_conts(out, a.arm, dry, shell=shell, tokenizer=a.tokenizer)
    else:
        if dry and a.tokenizer is None:
            print(">> stc teacher renders: skipped in the dry run (checked on the Mac and on the pod)", flush=True)
            return
        OP.stage_renders27(a.tokenizer)


if __name__ == "__main__":
    main()
