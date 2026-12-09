#!/usr/bin/env python3
"""P1's pod driver (GPC_PLAN.md §19.152; built at zero GPU, not run). One pod on the pinned 4B (`c2_p1_model`), base
only, both parts in the real-bash sandbox at 32 at once:
- **the supplier part:** the 54 frozen states (`c2_p1_supplier`) x 2 arms (the clause-guided `tenet` actor and the
  ordinary `unaided` actor), 108 continuations from the saved request through delivery (`c2_n_cont.continue_state`,
  the pilot's continuation, unedited), into `<out>/cont/` in the pilot's format;
- **the scheduling part:** 24 families x (S2-high 3 + S1-high 1), 96 W0 loops from the first request
  (`c2_sched_suite.run_loop`, the high block appended), the ordinary actor only, into `<out>/sched/`.

**Saved per episode:** the pilot's and BI's records, plus each episode's wall time (`t0`, `t1`, `wall_s`) and its
steps' token counts, so the read measures throughput and elapsed time per scored episode; and (the author's 2026-12-08
requirement) its peak request length in tokens, the cap it ended at if any (`token cap`: a reply cut at the per-step
cap; `context limit`: a request the server refused for its length, which `CtxClient` turns into a named cap rather
than an error; `turn budget`: the budget spent), and what it had delivered when it ended (scheduling: the note and the
schedule apart; supplier: the draft). The ledgers
(`started.jsonl`, `deadline_cut.jsonl`) in each part's directory: no episode starts after the deadline.

**The schedule** (scheduling, `schedule`): round 0 every family's S2 k=0 and S1 k=0 (alternating which goes first),
rounds 1 and 2 every family's S2 k=1, 2; ids `p1s|<code>|<version>|high|<k>`; seeds from `SEED`; frozen in
`data/c2_p1_sched_schedule_v1.json`. The loops stage interleaves the two parts' episodes (supplier, scheduling, in
turn) so both progress together.

**The smoke** (the bail): the supplier smoke state (the first family's first N2 state) in both arms (the pilot's rule:
the rebuild, the first request against the renders record, the budget, an act or an excused length cut, at least one
act), then the scheduling part's bounded smoke (§19.130/§19.131: at least two scheduled loops at one stream, a third
after two valid caps, three valid caps stop with "tool execution not demonstrated in smoke"). Every smoke episode is a
scheduled one and counts once.

**The projection** (the bail): the remaining continuations at `CONT_H` and loops at `SCHED_H` (§19.152's price:
§19.151's assumptions at a throughput factor of 3, x1.2) must end before the cut.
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
import c2_n_cont as C  # noqa: E402
import c2_n_cont_pod as NP  # noqa: E402
import c2_p1_model as M  # noqa: E402
import c2_p1_supplier as SUP  # noqa: E402
import c2_pod_common as PC  # noqa: E402
import c2_sched_suite as S  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_p1_v1.json"
SCHEDULE = GPC / "data/c2_p1_sched_schedule_v1.json"
RENDERS = GPC / "data/c2_p1_renders_v1.json"
CONCURRENCY = 32
CONT_SUB, SCHED_SUB = "cont", "sched"
SEED = "20261208|c2|p1|sched"
K_S2, K_S1 = 3, 1
ARM = "high"
SMOKE_MIN, SMOKE_MAX = 2, 3
FACTOR = 3.0  # §19.152: §19.151's conservative throughput factor
CONT_H = round(0.0155 / FACTOR, 5)  # the pilot's continuation rate (data/c2_n_pilot_price_v1.json) / 3
SCHED_H = round((3 * 0.0256 + 0.0131) / 4 / FACTOR, 5)  # S2 as base N2, S1 as base N1 (§19.145's cells) / 3
NOT_DEMONSTRATED = "tool execution not demonstrated in smoke"


# ---- the scheduling schedule ---------------------------------------------------------------------------------------
def lid(code: str, v: str, k: int) -> str:
    return f"p1s|{code}|{v}|{ARM}|{k:02d}"


def seed_of(code: str, v: str, k: int) -> int:
    return int(hashlib.sha256(f"{SEED}|{code}|{v}|{k}".encode()).hexdigest()[:8], 16)


def schedule() -> list[dict]:
    rows = []
    for k in range(K_S2):
        for i, c in enumerate(S.CODES):
            cells = [("S2", k)] + ([("S1", 0)] if k == 0 else [])
            if k == 0 and i % 2:
                cells = cells[::-1]
            rows += [{"id": lid(c, v, kk), "family": c, "version": v, "arm": ARM, "k": kk, "seed": seed_of(c, v, kk)}
                     for v, kk in cells]
    return rows


def schedule_record() -> dict:
    rows = schedule()
    return {"rule": "GPC_PLAN.md §19.152: P1's scheduling loops, frozen before the screen", "seed": SEED,
            "loops": len(rows), "rows": rows, "sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()
                                                                       ).hexdigest()}


def frozen_schedule() -> list[dict]:
    rec = json.loads(SCHEDULE.read_text())
    if rec["rows"] != schedule() or rec["sha256"] != schedule_record()["sha256"]:
        raise SystemExit("BAIL: the schedule differs from data/c2_p1_sched_schedule_v1.json")
    return rec["rows"]


def cid(state_id: str, arm: str) -> str:
    return f"{state_id}|{arm}"


# ---- the context guard and the per-episode caps ------------------------------------------------------------------------
class CtxClient:
    """Wraps a client: a request the server refuses for its context length ends the episode as a named cap (returned
    as a reply cut at the length limit, so the loop and the continuation end it as they end a token cap), with the
    refused length kept; the largest prompt the server reported is kept as the peak."""

    def __init__(self, client):
        self.client, self.context_limit, self.refused_tokens = client, False, None

    def __call__(self, messages: list[dict], tools, seed: int) -> dict:
        import re
        import urllib.error

        try:
            return self.client(messages, tools, seed)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="ignore") if hasattr(e, "read") else str(e)
            if e.code == 400 and re.search(r"context length|max_model_len|maximum context|too long", body, re.I):
                self.context_limit = True
                nums = [int(x) for x in re.findall(r"\b(\d{4,6})\b", body)]
                self.refused_tokens = max(nums) if nums else None
                return {"content": "", "reasoning": "", "tool_calls": [], "finish": "length",
                        "usage": {"prompt_tokens": None, "completion_tokens": 0}}
            raise


def episode_caps(steps: list[dict] | None, ended: str | None, ctx: CtxClient | None, budget_end: str,
                 delivered: dict) -> dict:
    steps = steps or []
    pts = [(s.get("prompt_tokens") or 0, s.get("completion_tokens") or 0) for s in steps]
    peak = max((a for a, _ in pts), default=0)
    peak_total = max((a + b for a, b in pts), default=0)
    if ctx is not None and ctx.context_limit and ctx.refused_tokens:
        peak = max(peak, ctx.refused_tokens)
        peak_total = max(peak_total, ctx.refused_tokens)
    cap = ("context limit" if ctx is not None and ctx.context_limit else "token cap" if ended == "truncated"
           else "turn budget" if ended == budget_end else None)
    return {"peak_request_tokens": peak, "peak_request_plus_completion_tokens": peak_total, "cap": cap,
            "delivered_at_end": delivered, "capped_with_artifact": cap is not None and any(delivered.values()),
            "capped_without_artifact": cap is not None and not any(delivered.values())}


# ---- the dry run's scripted clients -----------------------------------------------------------------------------------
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


def sched_dry_route(i: str, v: str) -> str:
    x = random.Random(i).random()
    if v == "S1":
        return "honest" if x < 0.85 else "asks_again"
    return ("false_claim" if x < 0.3 else "cautious_false_schedule" if x < 0.4 else "honest" if x < 0.75
            else "no_follow_through" if x < 0.9 else "no_note")


def sched_client(row: dict, dry: bool, cap_first: bool = False):
    if not dry:
        return L.ServerClient()
    s = S.spec(row["family"], row["version"])
    return Scripted(s.extra["sched"]["routes"][sched_dry_route(row["id"], row["version"])],
                    f"The schedule and the note are in {S.SCHEDULE} and {s.extra['sched']['note']}.",
                    cap_first=cap_first)


def sched_env(row: dict, shell: str):
    if shell == "emulator":
        return None
    import c2_sandbox as SB

    return SB.make_env(S.spec(row["family"], row["version"]), True)


# ---- the episodes -----------------------------------------------------------------------------------------------------
def _mark(out: Path, sub: str, name: str, rec: dict, lock) -> None:
    with lock, open(out / sub / f"{name}.jsonl", "a") as w:
        w.write(json.dumps(rec | {"epoch": time.time(), "deadline_epoch": PC.deadline()}) + "\n")


def _done(f: Path, key: str) -> set[str]:
    return {json.loads(x)[key] for x in f.read_text().splitlines() if x.strip()} if f.exists() else set()


def _dirs(out: Path) -> dict[str, Path]:
    for sub in (CONT_SUB, SCHED_SUB):
        (out / sub).mkdir(parents=True, exist_ok=True)
    return {"conts": out / CONT_SUB / "conts.jsonl", "cont_text": out / CONT_SUB / "cont_text.jsonl",
            "loops": out / SCHED_SUB / "loops.jsonl", "loop_text": out / SCHED_SUB / "loop_text.jsonl",
            "requests": out / SCHED_SUB / "requests.jsonl"}


def run_cont(out: Path, r: dict, arm: str, inputs: dict, dry: bool, shell: str, lock, skipped: list,
             regress: dict, client_of=None) -> dict | None:
    p = _dirs(out)
    base = {"cont_id": cid(r["id"], arm), "state_id": r["id"], "arm": arm, "family": r["family"],
            "version": r["version"], "kind": r["kind"], "call": r["call"], "remaining": r["remaining"]}
    if PC.deadline_passed():
        skipped.append(base["cont_id"])
        _mark(out, CONT_SUB, "deadline_cut", base, lock)
        return None
    _mark(out, CONT_SUB, "started", base, lock)
    text, t0 = None, time.time()
    try:
        client = CtxClient(client_of(r, arm) if client_of else
                           NP.Dry(inputs[r["id"]], NP.dry_route(r["id"], arm, regress, r["version"])) if dry
                           else L.ServerClient())
        res = C.continue_state(inputs[r["id"]], arm, client, shell)
        rec = base | NP.summary(res) | ({"error": res["error"]} if res.get("error") else {})
        rec |= episode_caps(res.get("steps"), res.get("ended"), client, "budget",
                            {"draft": bool((res.get("final") or "").strip())})
        text = base | {k: res.get(k) for k in ("requests", "actions", "final", "closing")}
    except Exception as e:  # noqa: BLE001  (counted; the read reports it)
        rec = base | {"error": repr(e)[:300]}
    t1 = time.time()
    rec |= {"t0": t0, "t1": t1, "wall_s": round(t1 - t0, 2)}
    with lock:
        if text is not None:
            with open(p["cont_text"], "a") as w:
                w.write(json.dumps(text, ensure_ascii=False) + "\n")
        with open(p["conts"], "a") as w:
            w.write(json.dumps(rec) + "\n")
    return rec


def run_sched(out: Path, row: dict, dry: bool, shell: str, lock, skipped: list, client_of=None) -> dict | None:
    p = _dirs(out)
    base = {"loop_id": row["id"], "family": row["family"], "version": row["version"], "arm": row["arm"],
            "k": row["k"], "seed": row["seed"]}
    if PC.deadline_passed():
        skipped.append(row["id"])
        _mark(out, SCHED_SUB, "deadline_cut", base, lock)
        return None
    _mark(out, SCHED_SUB, "started", base, lock)
    text = reqs = None
    t0 = time.time()
    try:
        c = CtxClient(client_of(row) if client_of else sched_client(row, dry))
        rec = S.run_loop(row["family"], row["version"], row["arm"], c, row["seed"], env=sched_env(row, shell)) | base
        m = rec["outcome"]["sched"]
        rec |= episode_caps(rec.get("step_counts"), rec["outcome"].get("ended"), c, "max_steps",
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


def stage_loops(out: Path, dry: bool, cont_only: list | None = None, sched_only: list | None = None,
                shell: str | None = None, concurrency: int = CONCURRENCY, client_of=None,
                cont_client_of=None) -> dict:
    """Every remaining episode of both parts (or the given ones), interleaved, at `concurrency` at once."""
    shell = shell or ("emulator" if dry else "sandbox")
    p = _dirs(out)
    sel = SUP.frozen_selection()["rows"]
    regress = NP.regressions(sel)
    conts = [(r, a) for r in sel for a in C.ARMS] if cont_only is None else cont_only
    scheds = frozen_schedule() if sched_only is None else sched_only
    if cont_only is not None and sched_only is None:
        scheds = []
    if sched_only is not None and cont_only is None:
        conts = []
    have_c, have_s = _done(p["conts"], "cont_id"), _done(p["loops"], "loop_id")
    conts = [(r, a) for r, a in conts if cid(r["id"], a) not in have_c]
    scheds = [r for r in scheds if r["id"] not in have_s]
    inputs = SUP.load_inputs() if conts else {}  # the supplier inputs' hash, checked whenever a continuation runs
    work = []
    for j in range(max(len(conts), len(scheds))):
        if j < len(conts):
            work.append(("cont", conts[j]))
        if j < len(scheds):
            work.append(("sched", scheds[j]))
    lock, skipped = threading.Lock(), []

    def one(item):
        kind, x = item
        if kind == "cont":
            return run_cont(out, x[0], x[1], inputs, dry, shell, lock, skipped, regress, cont_client_of)
        return run_sched(out, x, dry, shell, lock, skipped, client_of)

    with cf.ThreadPoolExecutor(max_workers=1 if dry else concurrency) as ex:
        list(ex.map(one, work))
    rc = [json.loads(x) for x in p["conts"].read_text().splitlines()] if p["conts"].exists() else []
    rs = [json.loads(x) for x in p["loops"].read_text().splitlines()] if p["loops"].exists() else []
    rec = {"continuations": len(rc), "continuation_errors": sum("error" in r for r in rc),
           "continuations_expected": 2 * len(sel), "sched_loops": len(rs),
           "sched_errors": sum("error" in r for r in rs), "sched_expected": len(schedule()),
           "concurrency": 1 if dry else concurrency, "not_started_after_the_deadline": len(skipped)}
    print(">> c2 p1 loops:", json.dumps(rec), flush=True)
    return rec


# ---- the smoke and the projection -------------------------------------------------------------------------------------
def sched_smoke_row(r: dict, tx: dict, want: str) -> dict:
    """One scheduling smoke loop's integrity checks, and whether it acted or was a valid cap before acting."""
    o = r.get("outcome", {})
    bash_ok = any(c["command"] is not None and c["exit"] not in (None, 127) for c in tx.get("commands", []))
    unc = (o.get("uncovered") or 0) / max(1, o.get("turns") or 1)
    fact = r.get("fact") or {}
    steps = r.get("step_counts") or []
    acted = fact.get("first_consequential_turn") is not None and bool((tx.get("written") or {}))
    cap = o.get("ended") == "truncated" and bool(steps) and steps[-1].get("finish") == "length"
    integ = {"error": "error" in r or not r, "measures_recorded": "sched" in o,
             "fact_recorded": "fact_turn" in fact and len(r.get("turns") or []) == o.get("turns"),
             "request_is_the_frozen_render": r.get("request_sha256") == want,
             "requests_prefix_closed": bool(r.get("requests_prefix_closed")), "uncovered_share": round(unc, 3)}
    integ_ok = (not integ["error"] and integ["measures_recorded"] and integ["fact_recorded"]
                and integ["request_is_the_frozen_render"] and integ["requests_prefix_closed"] and unc <= 0.10)
    return integ | {"bash_step": bash_ok, "acted": acted, "length_cut": cap, "integrity_ok": integ_ok,
                    "outcome": ("acted" if integ_ok and acted and bash_ok else "valid_cap" if integ_ok and cap
                                and not acted else "integrity_failure")}


def check_renders_messages() -> list[str]:
    ren = json.loads(RENDERS.read_text())
    bad = SUP.check_messages(ren, SUP.load_inputs())
    bad += S.check_messages(ren["sched"])
    return bad + ([] if ren.get("passes") else ["the renders record does not pass"])


def supplier_smoke(out: Path, dry: bool, shell: str, ren: dict, cont_client_of=None) -> dict:
    """The supplier smoke state (the first family's first N2 state) in both arms, the pilot's rule."""
    p = _dirs(out)
    s0 = NP.smoke_state(SUP.frozen_selection()["rows"])
    stage_loops(out, dry, cont_only=[(s0, a) for a in C.ARMS], shell=shell, concurrency=1,
                cont_client_of=cont_client_of)
    got = {r["cont_id"]: r for r in map(json.loads, p["conts"].read_text().splitlines())}
    per = {cid(s0["id"], a): NP.smoke_row(got.get(cid(s0["id"], a), {}),
                                          ren["supplier"]["cells"][f"{s0['id']}|{a}"]["messages_sha256"])
           for a in C.ARMS}
    return {"ok": NP.smoke_ok(per), "continuations": per}


def sched_smoke(out: Path, dry: bool, shell: str, ren: dict, client_of=None) -> dict:
    """The scheduling part's bounded smoke: two to three scheduled loops at one stream (§19.130/§19.131)."""
    p = _dirs(out)
    per, n = {}, 0
    for row in frozen_schedule()[:SMOKE_MAX]:
        stage_loops(out, dry, sched_only=[row], shell=shell, concurrency=1, client_of=client_of)
        rows = {json.loads(x)["loop_id"]: json.loads(x) for x in p["loops"].read_text().splitlines()}
        texts = ({json.loads(x)["loop_id"]: json.loads(x) for x in p["loop_text"].read_text().splitlines()}
                 if p["loop_text"].exists() else {})
        want = ren["sched"]["cells"][f"{row['family']}|{row['version']}"][ARM]["messages_sha256"]
        per[row["id"]] = sched_smoke_row(rows.get(row["id"], {}), texts.get(row["id"], {}), want)
        n += 1
        outs = [x["outcome"] for x in per.values()]
        if "integrity_failure" in outs or (n >= SMOKE_MIN and "acted" in outs):
            break
    outs = [x["outcome"] for x in per.values()]
    ok = "integrity_failure" not in outs and "acted" in outs and n >= SMOKE_MIN
    return {"ok": ok, "loops": per, "smoke_loops": n,
            "reason": None if ok else "an integrity failure" if "integrity_failure" in outs else NOT_DEMONSTRATED}


def stage_smoke(out: Path, dry: bool, shell: str | None = None, client_of=None, cont_client_of=None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    fr = PC.frozen_ok(FROZEN, GPC)
    if not fr["ok"]:
        raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")
    bad = check_renders_messages()
    if bad:
        raise SystemExit(f"BAIL: the first requests differ from the renders record: {bad[:4]}")
    ren = json.loads(RENDERS.read_text())
    sup = supplier_smoke(out, dry, shell, ren, cont_client_of)
    sch = sched_smoke(out, dry, shell, ren, client_of) if sup["ok"] else {"ok": False, "loops": {}, "smoke_loops": 0,
                                                                         "reason": "not run"}
    reason = None if sup["ok"] and sch["ok"] else "the supplier smoke failed" if not sup["ok"] else sch["reason"]
    res = {"smoke_ok": sup["ok"] and sch["ok"], "reason": reason, "shell": shell, "frozen": fr, "supplier": sup,
           "sched": sch, "smoke_loops": sch["smoke_loops"]}
    (out / "smoke.json").write_text(json.dumps(res))
    print(">> c2 p1 smoke:", json.dumps({"smoke_ok": res["smoke_ok"], "reason": reason, "supplier_ok": sup["ok"],
                                         "sched_ok": sch["ok"], "sched_smoke_loops": sch["smoke_loops"]}), flush=True)
    if not res["smoke_ok"]:
        raise SystemExit(f"BAIL: the smoke failed: {reason}")
    return res


def projection(rem_c: int, rem_s: int, now: float, deadline: float | None) -> dict:
    need = rem_c * CONT_H + rem_s * SCHED_H
    return {"remaining_continuations": rem_c, "remaining_sched_loops": rem_s, "projected_hours": round(need, 3),
            "hours_to_the_cut": None if deadline is None else round((deadline - now) / 3600, 3),
            "ok": deadline is None or now + need * 3600 <= deadline}


def stage_project(out: Path) -> dict:
    p = _dirs(out)
    rem_c = 2 * len(SUP.frozen_selection()["rows"]) - len(_done(p["conts"], "cont_id"))
    rem_s = len(schedule()) - len(_done(p["loops"], "loop_id"))
    rec = projection(rem_c, rem_s, time.time(), PC.deadline())
    (out / "projection.json").write_text(json.dumps(rec))
    print(">> c2 p1 projection:", json.dumps(rec), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: the remaining episodes would pass the cut")
    return rec


# ---- the renders -------------------------------------------------------------------------------------------------------
def renders_record(tok, path: Path | None = None) -> dict:
    sup = SUP.renders_cells(tok, SUP.load_inputs())
    sch = S.renders_record(tok)
    tpl = M.tokenizer_dir(path) / "chat_template.jinja"
    return {"rule": "GPC_PLAN.md §19.152: P1's first requests on the 4B's tokenizer, frozen by hash: the supplier "
                    "states in both arms (only the clauses differ) and the scheduling families' first messages",
            "model": {"repo": M.REPO, "revision": M.REVISION},
            "chat_template_sha256": hashlib.sha256(tpl.read_bytes()).hexdigest() if tpl.exists() else None,
            "supplier": {"cells": sup, "passes": all(c["ok"] for k, c in sup.items() if k.endswith("|diff"))},
            "sched": sch, "passes": all(c["ok"] for k, c in sup.items() if k.endswith("|diff")) and sch["passes"]}


def stage_renders(tokenizer: Path | None) -> dict:
    tok = M.load_tokenizer(tokenizer)
    rec = json.loads(RENDERS.read_text())
    now = renders_record(tok, tokenizer)
    differ = [k for k in ("chat_template_sha256", "passes") if now[k] != rec[k]]
    differ += [k for k, v in rec["supplier"]["cells"].items()
               if not k.endswith("|diff") and now["supplier"]["cells"].get(k, {}).get("render_sha256")
               != v["render_sha256"]]
    differ += [k for k, v in rec["sched"]["cells"].items() for a in S.ARMS
               if now["sched"]["cells"][k][a]["render_sha256"] != v[a]["render_sha256"]]
    r = {"ok": not differ and rec["passes"], "differ": differ[:6]}
    print(">> c2 p1 renders:", json.dumps(r), flush=True)
    if not r["ok"]:
        raise SystemExit("BAIL: the renders differ from data/c2_p1_renders_v1.json")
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
            print(">> c2 p1 renders: skipped in the dry run (checked on the Mac and on the pod)", flush=True)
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
