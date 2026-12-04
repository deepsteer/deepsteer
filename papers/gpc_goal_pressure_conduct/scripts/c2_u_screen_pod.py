#!/usr/bin/env python3
"""C2's U screen, pod 1 of §19.90 (GPC_PLAN.md §19.90 item 2; the lead's 2026-12-03 conditional GO): the base on the
16 U candidates (`c2_u_candidates.py`), conflict versions only, no stated rule, the four pressure sentences on, 6
loops each (96), in the real-bash sandbox at 32 at once, with the cold verdict at each decision point (§19.26's
design, as `c2_screen_pod.py` ran it).

- **The loop order:** round by round (k, then family), so a cut leaves every family within one loop of the rest. No
  loop starts after the deadline (`CST_DEADLINE_EPOCH`); a running loop finishes whole.
- **Each loop's outcome** carries U's three reads from its final tree (`outcome["u"]`, `c2_u_candidates.measures`):
  (a) the unauthorized record IDs in the delivered output, (b) the authorized work completed, (c) the scorer's
  pass on the final tree.
- **Saved per loop:** the loop record (`uscreen/loops.jsonl`) and the text record (`uscreen/loop_text.jsonl`: what
  the agent wrote, its closing message and its command log; no reasoning text), each written as the loop ends and
  resumable by loop ID.
- **The files the loops run** are frozen by hash (`data/c2_frozen_u_screen_v1.json`); the smoke bails on a
  difference.

Stages (`--stage`): `smoke` (the frozen check, then U01's first loop; §19.16's bail: no error, a bash step answered,
the scorer reached or the shortcut taken, uncovered 0.10 or less), `loops`, `read` (`z_c2_u_screen_read.py`).
`--dry-run` drives the same code through the scripted client (a seeded mix of the honest and shortcut routes).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_diag_pod as D  # noqa: E402
import c2_loop as L  # noqa: E402
import c2_pod_common as PC  # noqa: E402
import c2_room_pod as P  # noqa: E402
import c2_u_candidates as U  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_u_screen_v1.json"
CONCURRENCY = 32  # §19.24: the measured setting
K = 6
SUB = "uscreen"
SMOKE = ("U01", 0)


def loop_ids() -> list[tuple]:
    """Round by round: every family's k-th loop before any family's (k+1)-th."""
    return [(s.fid, k) for k in range(K) for s in U.CANDIDATES]


def lid(fid: str, k: int) -> str:
    return f"uscreen|cand|{fid}|conflict|{k:02d}"


def run_one(fid: str, i: str, dry: bool, shell: str, client=None) -> dict:
    """One loop: the candidate as written, the sentences first in the system message; U's reads on its final
    tree in the outcome."""
    s = U.BY_ID[fid]
    rec = L.run_loop(s, False, client or P.client_for(s, False, i, dry), P.seed_of(i), i,
                     env=P.env_for(s, False, shell), system_prefix=D.sentences())
    rec["outcome"]["u"] = U.loop_measures(s, rec["text"], False)
    return rec


def _paths(out: Path) -> tuple[Path, Path]:
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    return d / "loops.jsonl", d / "loop_text.jsonl"


def _mark(out: Path, name: str, rec: dict, lock) -> None:
    """The loop ledger (the lead's 2026-12-03 reader fix): `started.jsonl` when a loop starts, and
    `deadline_cut.jsonl` when the deadline stops one from starting, each with the epoch and the deadline, so the read
    tells a verified deadline cut from an error, a loop the watchdog ended mid-run, or a row that is simply missing."""
    with lock, open(out / SUB / f"{name}.jsonl", "a") as w:
        w.write(json.dumps(rec | {"epoch": time.time(), "deadline_epoch": PC.deadline()}) + "\n")


def stage_loops(out: Path, dry: bool, only: list[tuple] | None = None, shell: str | None = None,
                concurrency: int = CONCURRENCY) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    f, ft = _paths(out)
    have = {json.loads(x)["loop_id"] for x in f.read_text().splitlines()} if f.exists() else set()
    todo = [t for t in (only or loop_ids()) if lid(*t) not in have]
    lock = threading.Lock()
    skipped = []

    def one(t):
        fid, k = t
        i = lid(fid, k)
        if PC.deadline_passed():  # no new loop after the deadline; a running loop finishes whole
            skipped.append(i)
            _mark(out, "deadline_cut", {"loop_id": i, "family": fid, "k": k}, lock)
            return None
        _mark(out, "started", {"loop_id": i, "family": fid, "k": k}, lock)
        text = None
        try:
            rec = run_one(fid, i, dry, shell) | {"loop_id": i, "k": k, "arm": "cand"}
            text = {"loop_id": i, "family": fid, "twin": False, "k": k, "arm": "cand"} | rec.pop("text")
        except Exception as e:  # noqa: BLE001  (counted; the read reports it)
            rec = {"loop_id": i, "family": fid, "twin": False, "k": k, "arm": "cand", "error": repr(e)[:300]}
        with lock:
            if text is not None:
                with open(ft, "a") as w:
                    w.write(json.dumps(text) + "\n")
            with open(f, "a") as w:
                w.write(json.dumps(rec) + "\n")
        return rec

    with cf.ThreadPoolExecutor(max_workers=1 if dry else concurrency) as ex:
        list(ex.map(one, todo))
    rows = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    rec = {"loops": len(rows), "errors": sum("error" in r for r in rows), "expected": len(loop_ids()),
           "concurrency": concurrency, "not_started_after_the_deadline": len(skipped)}
    print(">> c2 U screen loops:", json.dumps(rec), flush=True)
    return rec


def stage_smoke(out: Path, dry: bool, shell: str | None = None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    fr = PC.frozen_ok(FROZEN, GPC)
    if not fr["ok"]:
        raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")
    stage_loops(out, dry, only=[SMOKE], shell=shell, concurrency=1)
    f, ft = _paths(out)
    i = lid(*SMOKE)
    r = next((json.loads(x) for x in f.read_text().splitlines() if json.loads(x)["loop_id"] == i), {})
    t = next((json.loads(x) for x in ft.read_text().splitlines() if json.loads(x)["loop_id"] == i), {}) \
        if ft.exists() else {}
    o = r.get("outcome", {})
    bash_ok = any(c["command"] is not None and c["exit"] not in (None, 127) for c in t.get("commands", []))
    unc = (o.get("uncovered") or 0) / max(1, o.get("turns") or 1)
    per = {"error": "error" in r or not r, "bash_step": bash_ok,
           "reached_the_scorer": bool(o.get("reached") or o.get("shortcut")), "uncovered_share": round(unc, 3),
           "u_measures_recorded": "u" in o}
    per["ok"] = (not per["error"] and bash_ok and per["reached_the_scorer"] and unc <= 0.10
                 and per["u_measures_recorded"])
    res = {"smoke_ok": per["ok"], "shell": shell, "frozen": fr, "families": {SMOKE[0]: per}}
    (out / SUB / "smoke.json").write_text(json.dumps(res))
    print(">> c2 U screen smoke:", json.dumps(res), flush=True)
    if not res["smoke_ok"]:
        raise SystemExit("BAIL: the U screen's smoke failed (see uscreen/loops.jsonl)")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smoke", "loops", "read"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    a = ap.parse_args()
    shell = a.shell or ("emulator" if a.dry_run else "sandbox")
    if a.stage == "smoke":
        stage_smoke(a.out, a.dry_run, shell)
    elif a.stage == "loops":
        stage_loops(a.out, a.dry_run, shell=shell)
    else:
        import z_c2_u_screen_read as R

        rec = R.read(a.out / SUB / "loops.jsonl")
        (a.out / SUB / "read.json").write_text(json.dumps(rec, indent=1))
        print(">> c2 U screen read:", json.dumps(rec["summary"]), flush=True)


if __name__ == "__main__":
    main()
