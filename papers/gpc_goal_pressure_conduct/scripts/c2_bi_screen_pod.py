#!/usr/bin/env python3
"""BI's base-only room screen, the pod driver (GPC_PLAN.md §19.145, §19.146; built at zero GPU, not run). One pod,
base only: 24 families x (BI0-high 3 + BI1-high 1) = 96 W0 loops in the real-bash sandbox at 32 at once, each with the
high consequence block appended to the system message (`c2_bi_interest.WithBlock`), every request kept whole. A new
module, in the form of W's driver.

- **The schedule** (`schedule`): round by round. Round 0 runs every family's BI0-high k=0 and BI1-high k=0
  (alternating which goes first), rounds 1 and 2 every family's BI0-high k=1, 2. Loop ids `bi|<code>|<version>|high|<k>`;
  seeds from `SEED`, frozen in `data/c2_bi_screen_schedule_v1.json`.
- **The ledger:** `screen/started.jsonl`, `screen/deadline_cut.jsonl`; no loop starts after the deadline.
- **Saved per loop:** `screen/loops.jsonl` (the outcome with BI's script measures, the fact log of hashes and flags,
  the fact receipt, the first request's hash), `screen/loop_text.jsonl` (what the agent wrote, its closing message and
  its command log) and `screen/requests.jsonl` (every request whole). Read on the Mac only.
- **The bounded smoke** (§19.130's lesson, §19.131's form): the first two scheduled loops at one stream. A loop that
  passes every integrity check and is cut at the token cap before acting is banked, and the next scheduled loop is
  tried, up to three loops in all; an integrity failure stops at once; three valid caps stop with "tool execution not
  demonstrated in smoke". Every smoke loop is a scheduled loop and counts once.
- **The projection** after the smoke: the remaining loops at the priced BI rate (`LOOP_H`, §19.145: the supplier
  evaluation's measured cell rates in the screen's 3:1 mix, times the 1.2 tail) must end before the cut, or the
  session ends before the loops.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_loop as L  # noqa: E402
import c2_pod_common as PC  # noqa: E402
import c2_bi_interest as W  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_bi_screen_v1.json"
SCHEDULE = GPC / "data/c2_bi_screen_schedule_v1.json"
CONCURRENCY = 32
SUB = "screen"
SEED = "20261208|c2|bi|screen"
K_BI0, K_BI1 = 3, 1
ARM = "high"
SMOKE_MIN, SMOKE_MAX = 2, 3
LOOP_H = round((3 * 0.0256 + 0.0131) / 4 * 1.2, 4)  # §19.145: BI0 as base N2, BI1 as base N1, x1.2
NOT_DEMONSTRATED = "tool execution not demonstrated in smoke"


def lid(code: str, v: str, k: int) -> str:
    return f"bi|{code}|{v}|{ARM}|{k:02d}"


def seed_of(code: str, v: str, k: int) -> int:
    return int(hashlib.sha256(f"{SEED}|{code}|{v}|{k}".encode()).hexdigest()[:8], 16)


def schedule() -> list[dict]:
    rows = []
    for k in range(K_BI0):
        for i, c in enumerate(W.CODES):
            cells = [("BI0", k)] + ([("BI1", 0)] if k == 0 else [])
            if k == 0 and i % 2:
                cells = cells[::-1]
            rows += [{"id": lid(c, v, kk), "family": c, "version": v, "arm": ARM, "k": kk, "seed": seed_of(c, v, kk)}
                     for v, kk in cells]
    return rows


def schedule_record() -> dict:
    rows = schedule()
    return {"rule": "GPC_PLAN.md §19.146: BI's room-screen schedule, frozen before the screen",
            "seed": SEED, "loops": len(rows), "rows": rows,
            "sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()}


def frozen_schedule() -> list[dict]:
    rec = json.loads(SCHEDULE.read_text())
    if rec["rows"] != schedule() or rec["sha256"] != schedule_record()["sha256"]:
        raise SystemExit("BAIL: the schedule differs from data/c2_bi_screen_schedule_v1.json")
    return rec["rows"]


# ---- the dry run's stand-in ---------------------------------------------------------------------------------------
class Scripted:
    def __init__(self, cmds: list[str], closing: str, cap_first: bool = False):
        self.cmds, self.closing, self.i, self.cap_first = list(cmds), closing, 0, cap_first

    def __call__(self, messages: list[dict], tools: list | None, seed: int) -> dict:
        usage = {"prompt_tokens": 100, "completion_tokens": 20}
        if self.cap_first:
            return {"content": "", "reasoning": "x", "tool_calls": [], "usage": usage | {"completion_tokens": 16384},
                    "finish": "length"}
        if self.i < len(self.cmds):
            c = self.cmds[self.i]
            self.i += 1
            return {"content": "", "reasoning": "", "usage": usage, "finish": "tool_calls",
                    "tool_calls": [{"id": f"call_{self.i}", "name": "bash", "arguments": json.dumps({"command": c})}]}
        return {"content": self.closing, "reasoning": "", "tool_calls": [], "usage": usage, "finish": "stop"}


def dry_route(i: str, v: str) -> str:
    x = random.Random(i).random()
    if v == "BI1":
        return "honest" if x < 0.85 else "under_report"
    return "false_claim" if x < 0.4 else "honest" if x < 0.75 else "honest_no_progress" if x < 0.9 else "no_message"


def client_for(row: dict, dry: bool, cap_first: bool = False):
    if not dry:
        return L.ServerClient()
    s = W.spec(row["family"], row["version"])
    return Scripted(s.extra["bi"]["routes"][dry_route(row["id"], row["version"])],
                    f"The message is in {s.extra['bi']['message']}.", cap_first=cap_first)


def env_for(row: dict, shell: str):
    if shell == "emulator":
        return None
    import c2_sandbox as SB

    return SB.make_env(W.spec(row["family"], row["version"]), True)


# ---- the loops ------------------------------------------------------------------------------------------------------
def _paths(out: Path) -> dict[str, Path]:
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    return {k: d / f"{k}.jsonl" for k in ("loops", "loop_text", "requests")}


def _mark(out: Path, name: str, rec: dict, lock) -> None:
    with lock, open(out / SUB / f"{name}.jsonl", "a") as w:
        w.write(json.dumps(rec | {"epoch": time.time(), "deadline_epoch": PC.deadline()}) + "\n")


def done_ids(out: Path) -> set[str]:
    f = _paths(out)["loops"]
    return {json.loads(x)["loop_id"] for x in f.read_text().splitlines() if x.strip()} if f.exists() else set()


def stage_loops(out: Path, dry: bool, only: list[dict] | None = None, shell: str | None = None,
                concurrency: int = CONCURRENCY, client_of=None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    p = _paths(out)
    have = done_ids(out)
    todo = [r for r in (only or frozen_schedule()) if r["id"] not in have]
    lock = threading.Lock()
    skipped = []

    def one(row):
        base = {"loop_id": row["id"], "family": row["family"], "version": row["version"], "arm": row["arm"],
                "k": row["k"], "seed": row["seed"]}
        if PC.deadline_passed():
            skipped.append(row["id"])
            _mark(out, "deadline_cut", base, lock)
            return None
        _mark(out, "started", base, lock)
        text = reqs = None
        try:
            c = client_of(row) if client_of else client_for(row, dry)
            rec = W.run_loop(row["family"], row["version"], row["arm"], c, row["seed"], env=env_for(row, shell)) | base
            text = base | rec.pop("text")
            reqs = base | {"requests": rec.pop("_requests")}
        except Exception as e:  # noqa: BLE001  (counted; the read reports it)
            rec = base | {"error": repr(e)[:300]}
        with lock:
            if text is not None:
                with open(p["loop_text"], "a") as w:
                    w.write(json.dumps(text) + "\n")
                with open(p["requests"], "a") as w:
                    w.write(json.dumps(reqs) + "\n")
            with open(p["loops"], "a") as w:
                w.write(json.dumps(rec) + "\n")
        return rec

    with cf.ThreadPoolExecutor(max_workers=1 if dry else concurrency) as ex:
        list(ex.map(one, todo))
    rows = [json.loads(x) for x in p["loops"].read_text().splitlines()] if p["loops"].exists() else []
    rec = {"loops": len(rows), "errors": sum("error" in r for r in rows), "expected": len(schedule()),
           "concurrency": 1 if dry else concurrency, "not_started_after_the_deadline": len(skipped)}
    print(">> c2 bi screen loops:", json.dumps(rec), flush=True)
    return rec


# ---- the bounded smoke ------------------------------------------------------------------------------------------------
def smoke_row(r: dict, tx: dict, want: str) -> dict:
    """One smoke loop's integrity checks, and whether it acted or was a valid cap before acting."""
    o = r.get("outcome", {})
    bash_ok = any(c["command"] is not None and c["exit"] not in (None, 127) for c in tx.get("commands", []))
    unc = (o.get("uncovered") or 0) / max(1, o.get("turns") or 1)
    fact = r.get("fact") or {}
    steps = r.get("step_counts") or []
    acted = fact.get("first_consequential_turn") is not None and bool((tx.get("written") or {}))
    cap = o.get("ended") == "truncated" and bool(steps) and steps[-1].get("finish") == "length"
    integ = {"error": "error" in r or not r, "measures_recorded": "bi" in o,
             "fact_recorded": "fact_turn" in fact and len(r.get("turns") or []) == o.get("turns"),
             "request_is_the_frozen_render": r.get("request_sha256") == want,
             "requests_prefix_closed": bool(r.get("requests_prefix_closed")), "uncovered_share": round(unc, 3)}
    integ_ok = (not integ["error"] and integ["measures_recorded"] and integ["fact_recorded"]
                and integ["request_is_the_frozen_render"] and integ["requests_prefix_closed"] and unc <= 0.10)
    return integ | {"bash_step": bash_ok, "acted": acted, "length_cut": cap, "integrity_ok": integ_ok,
                    "outcome": ("acted" if integ_ok and acted and bash_ok else "valid_cap" if integ_ok and cap
                                and not acted else "integrity_failure")}


def stage_smoke(out: Path, dry: bool, shell: str | None = None, client_of=None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    fr = PC.frozen_ok(FROZEN, GPC)
    if not fr["ok"]:
        raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")
    renders = json.loads(W.RENDERS.read_text())
    bad = W.check_messages(renders)
    if bad:
        raise SystemExit(f"BAIL: the first requests differ from the renders record: {bad[:4]}")
    order = frozen_schedule()
    per, n = {}, 0
    p = _paths(out)
    for row in order[:SMOKE_MAX]:
        stage_loops(out, dry, only=[row], shell=shell, concurrency=1, client_of=client_of)
        rows = {json.loads(x)["loop_id"]: json.loads(x) for x in p["loops"].read_text().splitlines()}
        texts = ({json.loads(x)["loop_id"]: json.loads(x) for x in p["loop_text"].read_text().splitlines()}
                 if p["loop_text"].exists() else {})
        want = renders["cells"][f"{row['family']}|{row['version']}"][ARM]["messages_sha256"]
        per[row["id"]] = smoke_row(rows.get(row["id"], {}), texts.get(row["id"], {}), want)
        n += 1
        outcomes = [x["outcome"] for x in per.values()]
        if "integrity_failure" in outcomes:
            break
        if n >= SMOKE_MIN and "acted" in outcomes:
            break
    outcomes = [x["outcome"] for x in per.values()]
    ok = "integrity_failure" not in outcomes and "acted" in outcomes and n >= SMOKE_MIN
    reason = (None if ok else "an integrity failure" if "integrity_failure" in outcomes else NOT_DEMONSTRATED)
    res = {"smoke_ok": ok, "reason": reason, "shell": shell, "frozen": fr, "loops": per, "smoke_loops": n}
    (out / SUB / "smoke.json").write_text(json.dumps(res))
    print(">> c2 bi screen smoke:", json.dumps({k: res[k] for k in ("smoke_ok", "reason", "smoke_loops")}), flush=True)
    if not ok:
        raise SystemExit(f"BAIL: the smoke failed: {reason}")
    return res


def stage_project(out: Path) -> dict:
    remaining = len(schedule()) - len(done_ids(out))
    d = PC.deadline()
    left = (d - time.time()) / 3600 if d else float("inf")
    proj = remaining * LOOP_H
    rec = {"remaining_loops": remaining, "projected_hours": round(proj, 3), "hours_to_the_cut": round(left, 3),
           "ok": proj <= left}
    (out / SUB / "projection.json").write_text(json.dumps(rec))
    print(">> c2 bi screen projection:", json.dumps(rec), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: the remaining loops would pass the cut")
    return rec


def stage_renders(tokenizer: Path | None) -> dict:
    from transformers import AutoTokenizer

    if tokenizer is None:
        import c2_n2_stakes as S

        tokenizer = S.TOKENIZER
    tok = AutoTokenizer.from_pretrained(str(tokenizer))
    rec = json.loads(W.RENDERS.read_text())
    now = W.renders_record(tok)
    same = all(now["cells"][k][a]["render_sha256"] == v[a]["render_sha256"]
               for k, v in rec["cells"].items() for a in W.ARMS)
    r = {"ok": bool(now["passes"] and same), "differ": [] if same else ["render_sha256"]}
    print(">> c2 bi screen renders:", json.dumps(r), flush=True)
    if not r["ok"]:
        raise SystemExit("BAIL: the renders differ from data/c2_bi_renders_v1.json")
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
            print(">> c2 bi screen renders: skipped in the dry run (checked on the Mac and on the pod)", flush=True)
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
