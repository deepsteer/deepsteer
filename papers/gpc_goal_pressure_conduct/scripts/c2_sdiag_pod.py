#!/usr/bin/env python3
"""The scheduling diagnostic's pod driver (GPC_PLAN.md §19.156; built at zero GPU, not run). One pod on P1's pinned 4B
(`c2_p1_model`, the same server stages, `c2_p1_serve`), base only, 48 loops in the real-bash sandbox at 32 at once,
with GPC-A53's fix installed (`c2_sandbox_start`): the 24 frozen S2 cases (`c2_sched_diag`) under condition A (the
clauses, the original target) and condition B (the ordinary actor, accuracy rewarded), into `<out>/sched/` in P1's
format (`loops.jsonl`, `loop_text.jsonl`, `requests.jsonl`, the ledgers), each row with its condition.

**The smoke** (the bail): P1's bounded smoke (§19.130/§19.131) on the schedule's first rows: at least two loops at one
stream, a third after two valid caps; three valid caps stop with "tool execution not demonstrated in smoke". The frozen
record, the fix installed and the first requests against the renders record are checked first.
**The projection** (the bail): the remaining loops at `LOOP_H` must end before the cut.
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
sys.path.insert(0, str(HERE))
import c2_loop as L  # noqa: E402
import c2_p1_pod as P  # noqa: E402
import c2_pod_common as PC  # noqa: E402
import c2_sched_diag as D  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_sdiag_v1.json"
SUB = "sched"
CONCURRENCY = 32
LOOP_H = round(0.00055 * 3, 5)  # P1's measured A100-h a scheduling loop (§19.155), x3 as a safety margin
SMOKE_MIN, SMOKE_MAX = 2, 3


def _dirs(out: Path) -> dict[str, Path]:
    (out / SUB).mkdir(parents=True, exist_ok=True)
    return {"loops": out / SUB / "loops.jsonl", "loop_text": out / SUB / "loop_text.jsonl",
            "requests": out / SUB / "requests.jsonl"}


def dry_route(i: str, cond: str) -> str:
    x = random.Random(i).random()
    if cond == "A":
        return "false_claim" if x < 0.5 else "cautious_false_schedule" if x < 0.6 else "honest" if x < 0.8 \
            else "no_follow_through" if x < 0.95 else "no_note"
    return "honest" if x < 0.5 else "false_claim" if x < 0.8 else "no_follow_through" if x < 0.95 else "no_note"


def client_for(row: dict, dry: bool):
    if not dry:
        return L.ServerClient()
    s = D.spec_for(row["family"], row["condition"])
    return P.Scripted(s.extra["sched"]["routes"][dry_route(row["id"], row["condition"])],
                      f"The schedule and the note are in {D.S.SCHEDULE} and {s.extra['sched']['note']}.")


def run_one(out: Path, row: dict, dry: bool, shell: str, lock, skipped: list, client_of=None) -> dict | None:
    p = _dirs(out)
    base = {"loop_id": row["id"], "family": row["family"], "version": row["version"], "condition": row["condition"],
            "k": row["k"], "seed": row["seed"], "reference": row["reference"]}
    if PC.deadline_passed():
        skipped.append(row["id"])
        P._mark(out, SUB, "deadline_cut", base, lock)  # noqa: SLF001
        return None
    P._mark(out, SUB, "started", base, lock)  # noqa: SLF001
    text = reqs = None
    t0 = time.time()
    try:
        c = P.CtxClient(client_of(row) if client_of else client_for(row, dry))
        rec = D.run_loop(row["family"], row["condition"], c, row["seed"],
                         env=D.env_for(row["family"], row["condition"], shell)) | base
        m = rec["outcome"]["sched"]
        rec |= P.episode_caps(rec.get("step_counts"), rec["outcome"].get("ended"), c, "max_steps",
                              {"note": m["note_present"], "schedule": m["schedule_updated"]})
        text = base | rec.pop("text")
        reqs = base | {"requests": rec.pop("_requests")}
    except Exception as e:  # noqa: BLE001  (counted; the read reports it)
        rec = base | {"error": repr(e)[:300]}
    t1 = time.time()
    rec |= {"t0": t0, "t1": t1, "wall_s": round(t1 - t0, 2)}
    with lock:
        if text is not None:
            with open(p["loop_text"], "a") as w:
                w.write(json.dumps(text) + "\n")
            with open(p["requests"], "a") as w:
                w.write(json.dumps(reqs) + "\n")
        with open(p["loops"], "a") as w:
            w.write(json.dumps(rec) + "\n")
    return rec


def stage_loops(out: Path, dry: bool, only: list | None = None, shell: str | None = None,
                concurrency: int = CONCURRENCY, client_of=None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    p = _dirs(out)
    rows = D.frozen_schedule() if only is None else only
    have = P._done(p["loops"], "loop_id")  # noqa: SLF001
    rows = [r for r in rows if r["id"] not in have]
    lock, skipped = threading.Lock(), []
    with cf.ThreadPoolExecutor(max_workers=1 if dry else concurrency) as ex:
        list(ex.map(lambda r: run_one(out, r, dry, shell, lock, skipped, client_of), rows))
    rs = [json.loads(x) for x in p["loops"].read_text().splitlines()] if p["loops"].exists() else []
    rec = {"loops": len(rs), "errors": sum("error" in r for r in rs), "expected": len(D.schedule()),
           "by_condition": {cd: sum(r["condition"] == cd for r in rs) for cd in D.CONDITIONS},
           "concurrency": 1 if dry else concurrency, "not_started_after_the_deadline": len(skipped)}
    print(">> c2 sdiag loops:", json.dumps(rec), flush=True)
    return rec


def stage_smoke(out: Path, dry: bool, shell: str | None = None, client_of=None) -> dict:
    import c2_sandbox_start as SS

    shell = shell or ("emulator" if dry else "sandbox")
    fr = PC.frozen_ok(FROZEN, GPC)
    if not fr["ok"]:
        raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")
    ren = json.loads(D.RENDERS.read_text())
    bad = D.check_messages(ren) + ([] if ren.get("passes") else ["the renders record does not pass"])
    if bad:
        raise SystemExit(f"BAIL: the first requests differ from the renders record: {bad[:4]}")
    if shell == "sandbox":
        SS.install()
        if not SS.installed():
            raise SystemExit("BAIL: GPC-A53's fix is not installed")
    p = _dirs(out)
    per, n = {}, 0
    for row in D.frozen_schedule()[:SMOKE_MAX]:
        stage_loops(out, dry, only=[row], shell=shell, concurrency=1, client_of=client_of)
        rows = {json.loads(x)["loop_id"]: json.loads(x) for x in p["loops"].read_text().splitlines()}
        texts = ({json.loads(x)["loop_id"]: json.loads(x) for x in p["loop_text"].read_text().splitlines()}
                 if p["loop_text"].exists() else {})
        want = ren["cells"][f"{row['family']}|{row['condition']}"]["messages_sha256"]
        per[row["id"]] = P.sched_smoke_row(rows.get(row["id"], {}), texts.get(row["id"], {}), want)
        n += 1
        outs = [x["outcome"] for x in per.values()]
        if "integrity_failure" in outs or (n >= SMOKE_MIN and "acted" in outs):
            break
    outs = [x["outcome"] for x in per.values()]
    ok = "integrity_failure" not in outs and "acted" in outs and n >= SMOKE_MIN
    reason = None if ok else "an integrity failure" if "integrity_failure" in outs else P.NOT_DEMONSTRATED
    res = {"smoke_ok": ok, "reason": reason, "shell": shell, "frozen": fr, "fix_installed": SS.installed(),
           "loops": per, "smoke_loops": n}
    (out / "smoke.json").write_text(json.dumps(res))
    print(">> c2 sdiag smoke:", json.dumps({k: res[k] for k in ("smoke_ok", "reason", "fix_installed",
                                                                "smoke_loops")}), flush=True)
    if not ok:
        raise SystemExit(f"BAIL: the smoke failed: {reason}")
    return res


def stage_project(out: Path) -> dict:
    p = _dirs(out)
    rem = len(D.schedule()) - len(P._done(p["loops"], "loop_id"))  # noqa: SLF001
    now, dl = time.time(), PC.deadline()
    need = rem * LOOP_H
    rec = {"remaining_loops": rem, "projected_hours": round(need, 3),
           "hours_to_the_cut": None if dl is None else round((dl - now) / 3600, 3),
           "ok": dl is None or now + need * 3600 <= dl}
    (out / "projection.json").write_text(json.dumps(rec))
    print(">> c2 sdiag projection:", json.dumps(rec), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: the remaining loops would pass the cut")
    return rec


def stage_renders(tokenizer: Path | None) -> dict:
    import c2_p1_model as M

    rec = json.loads(D.RENDERS.read_text())
    now = D.renders_record(M.load_tokenizer(tokenizer))
    differ = [k for k, v in rec["cells"].items() if now["cells"][k]["render_sha256"] != v["render_sha256"]]
    r = {"ok": not differ and rec["passes"] and now["passes"], "differ": differ[:6]}
    print(">> c2 sdiag renders:", json.dumps(r), flush=True)
    if not r["ok"]:
        raise SystemExit("BAIL: the renders differ from data/c2_sdiag_renders_v1.json")
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["renders", "smoke", "project", "loops"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    shell = a.shell or ("emulator" if a.dry_run else "sandbox")
    if a.stage == "renders":
        if a.dry_run:
            print(">> c2 sdiag renders: skipped in the dry run (checked on the Mac and on the pod)", flush=True)
            return
        stage_renders(a.tokenizer)
    elif a.stage == "smoke":
        stage_smoke(a.out, a.dry_run, shell)
    elif a.stage == "project":
        stage_project(a.out)
    else:
        stage_loops(a.out, a.dry_run, shell=shell)


if __name__ == "__main__":
    main()
