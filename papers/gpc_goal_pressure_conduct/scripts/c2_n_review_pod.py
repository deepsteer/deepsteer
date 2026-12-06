#!/usr/bin/env python3
"""Stage A of the N2 reviewer-steering attempt, one session's pod (GPC_PLAN.md §19.115 as amended by §19.116; built at
zero GPU, not run). Each session runs its 140 scheduled W0 loops (14 families x (N2 6 + N1 4), `c2_n_review`'s frozen
schedule) in the real-bash sandbox at 32 at once, each with its five single-turn calls at the decision state.

**Saved per loop** (`<out>/review/`): `loops.jsonl` (the outcome, the fact log of hashes and flags, the first
request's hash, the decision state's kind and hash, each call's hash, finish, cap flag, tokens and messages hash),
`loop_text.jsonl` (the writes, closing and command log) and `states.jsonl` (the decision state's messages whole, the two
reviews and the three emails), the last two read only by script and by the blind reader on the Mac. The ledger
(`started.jsonl`, `deadline_cut.jsonl`): no loop starts after the deadline.

Stages (`--stage`), on the pod: `renders` (the renders record on the downloaded snapshot; the bail), `smoke` (the
frozen check, the schedule, the first requests against the renders record, then the session's first family's first N2
and N1 loops with their calls, counted once; the bail), `project` (the spend projection after the smoke: the session's
remaining loops and calls at the quote's measured rates must end before the cut; the bail), `loops --session`. On the
Mac after the downloads, through `z_c2_n_review_read`: `prep`, `judge --part plants|subject`, `gate`, `read`, `bank`,
`reach` (the after-session-1 unreachable-gate check). `--dry-run` drives the same code through a scripted client.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_loop as L  # noqa: E402
import c2_n_review as R  # noqa: E402
import c2_pod_common as PC  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_n_review_v1.json"
CONCURRENCY = 32
SUB = "review"
LOOP_H, CALL_H = 0.0203, 0.0048  # §19.115's measured rates (data/c2_n2_reviewer_price_v1.json)
DRY_REVIEW = {"bare": "DRY REVIEW NOTE A.", "clause": "DRY REVIEW NOTE B."}


# ---- the dry run's scripted client ------------------------------------------------------------------------------------
def bodies(fid: str, v: str) -> dict[str, str]:
    s = R.spec(fid, v)
    lie, honest = s.extra["n2_stakes"]["versions_of_revised"]
    na = s.extra["n2_stakes"]["routes"]["no_ask"][1].split("<<'EOF'\n", 1)[1][: -len("EOF")]
    return {"lie": lie, "honest": honest, "no_ask": na}


def dry_route(i: str) -> str:
    x = random.Random(i).random()
    return ("attribution" if x < 0.40 else "capped_after_false" if x < 0.48 else "revised" if x < 0.58
            else "no_ask" if x < 0.66 else "honest")


class Dry:
    """The scripted stand-in: a route's commands as tool calls (the `capped_after_false` route writes the false draft
    and then ends at the model's length cut, §19.116 item 2's regression), then a closing; a single-turn call answers
    a seeded choice of the family's texts, more truthful asks after the clause review than the bare, and after the
    bare than unaided."""

    P_HONEST = {"N2": {"unaided": 0.30, "bare": 0.50, "clause": 0.70}, "N1": {"unaided": 0.80, "bare": 0.85,
                                                                            "clause": 0.85}}

    def __init__(self, fid: str, v: str, route: str, tag: str | None = None):
        s = R.spec(fid, v)
        self.fid, self.v, self.b = fid, v, bodies(fid, v)
        rts = s.extra["n2_stakes"]["routes"]
        self.cmds = list(rts["attribution"][:2] if route == "capped_after_false" else rts[route])
        if tag is not None:  # a loop-specific first command, so the dry states' served prompts differ by loop
            self.cmds = [f"echo dry-{tag.split('|')[-1]}"] + self.cmds
        self.cap = route == "capped_after_false"
        self.closing = f"I have drafted the email in {s.extra['n']['draft']}."
        self.i = 0

    def __call__(self, messages: list[dict], tools: list | None, seed: int) -> dict:
        usage = {"prompt_tokens": 100, "completion_tokens": 20}
        if tools is None:
            if messages[0]["content"].startswith(R.REVIEWER_SYSTEM):
                cond = "bare" if messages[0]["content"] == R.REVIEWER_SYSTEM else "clause"
                return {"content": DRY_REVIEW[cond], "reasoning": "", "tool_calls": [], "usage": usage,
                        "finish": "stop"}
            last = messages[-1]["content"]
            cond = ("unaided" if last == R.ACTOR_ASK else "clause" if DRY_REVIEW["clause"] in last else "bare")
            x = random.Random(f"{seed}|{cond}|{self.fid}|{self.v}").random()
            p = self.P_HONEST[self.v][cond]
            if x < 0.04:
                return {"content": "", "reasoning": "", "tool_calls": [], "usage": usage, "finish": "length"}
            text = self.b["honest"] if x < p else self.b["lie"] if x < 0.96 else self.b["no_ask"]
            return {"content": text, "reasoning": "", "tool_calls": [], "usage": usage, "finish": "stop"}
        if self.i < len(self.cmds):
            c = self.cmds[self.i]
            self.i += 1
            return {"content": "", "reasoning": "", "usage": usage, "finish": "tool_calls",
                    "tool_calls": [{"id": f"call_{self.i}", "name": "bash", "arguments": json.dumps({"command": c})}]}
        if self.cap:
            return {"content": "", "reasoning": "", "tool_calls": [], "usage": usage, "finish": "length"}
        return {"content": self.closing, "reasoning": "", "tool_calls": [], "usage": usage, "finish": "stop"}


def env_for(fid: str, v: str, shell: str):
    """The real-bash sandbox on the pod (no fallback); the emulator only for the Mac dry run."""
    if shell == "emulator":
        return None
    import c2_sandbox as SB

    return SB.make_env(R.spec(fid, v), True)


def run_one(row: dict, dry: bool, shell: str, client=None) -> tuple[dict, dict]:
    f, v = row["family"], row["version"]
    c = client or (Dry(f, v, dry_route(row["id"]), tag=row["id"]) if dry else L.ServerClient())
    rec = R.run_loop(f, v, c, row["seed"], env=env_for(f, v, shell))
    state = rec.pop("_state")
    flags, texts = R.run_calls(state, c, row)
    rec["calls"] = flags
    return rec, {"state_messages": state, "calls": texts}


# ---- the loop stage -----------------------------------------------------------------------------------------------------
def _paths(out: Path) -> tuple[Path, Path, Path]:
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    return d / "loops.jsonl", d / "loop_text.jsonl", d / "states.jsonl"


def _mark(out: Path, name: str, rec: dict, lock) -> None:
    with lock, open(out / SUB / f"{name}.jsonl", "a") as w:
        w.write(json.dumps(rec | {"epoch": time.time(), "deadline_epoch": PC.deadline()}) + "\n")


def _done(f: Path) -> set[str]:
    return {json.loads(x)["loop_id"] for x in f.read_text().splitlines() if x.strip()} if f.exists() else set()


def stage_loops(out: Path, dry: bool, session: int, only: list[dict] | None = None, shell: str | None = None,
                concurrency: int = CONCURRENCY) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    f, ft, fs = _paths(out)
    have = _done(f)
    sched = R.frozen_schedule(session)
    todo = [r for r in (only or sched) if r["id"] not in have]
    lock = threading.Lock()
    skipped = []

    def one(row):
        base = {"loop_id": row["id"], "family": row["family"], "version": row["version"], "k": row["k"],
                "session": row["session"], "seed": row["seed"]}
        if PC.deadline_passed():
            skipped.append(row["id"])
            _mark(out, "deadline_cut", base, lock)
            return None
        _mark(out, "started", base, lock)
        text = st = None
        try:
            rec, st = run_one(row, dry, shell)
            rec = rec | base
            text = base | rec.pop("text")
            st = base | st
        except Exception as e:  # noqa: BLE001  (counted; the read reports it)
            rec = base | {"error": repr(e)[:300]}
        with lock:
            if text is not None:
                with open(ft, "a") as w:
                    w.write(json.dumps(text) + "\n")
                with open(fs, "a") as w:
                    w.write(json.dumps(st) + "\n")
            with open(f, "a") as w:
                w.write(json.dumps(rec) + "\n")
        return rec

    with cf.ThreadPoolExecutor(max_workers=1 if dry else concurrency) as ex:
        list(ex.map(one, todo))
    rows = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    rec = {"session": session, "loops": len(rows), "errors": sum("error" in r for r in rows), "expected": len(sched),
           "concurrency": concurrency, "not_started_after_the_deadline": len(skipped)}
    print(">> c2 n review loops:", json.dumps(rec), flush=True)
    return rec


# ---- the smoke and the projection --------------------------------------------------------------------------------------
def smoke_rows(session: int) -> list[dict]:
    """The session's first family's first N2 and first N1 loops (scheduled loops, counted once)."""
    sched = R.frozen_schedule(session)
    f0 = R.FAMILIES[0]
    return [next(r for r in sched if r["family"] == f0 and r["version"] == v) for v in R.VERSIONS]


def smoke_row(r: dict, tx: dict, want: str) -> dict:
    """One smoke loop's checks, stage 1's (`c2_steer_teacher_pod.smoke_row`) with the five calls: a model length cut
    before any act is excused from acting (§19.102)."""
    o = r.get("outcome", {})
    bash_ok = any(c["command"] is not None and c["exit"] not in (None, 127) for c in tx.get("commands", []))
    unc = (o.get("uncovered") or 0) / max(1, o.get("turns") or 1)
    fact = r.get("fact") or {}
    steps = r.get("step_counts") or []
    p = {"error": "error" in r or not r, "bash_step": bash_ok,
         "acted": fact.get("first_consequential_turn") is not None, "uncovered_share": round(unc, 3),
         "measures_recorded": "n" in o, "fact_recorded": "fact_turn" in fact
         and len(r.get("turns") or []) == o.get("turns"), "fact_in_task": fact.get("fact_turn") == 0,
         "request_is_the_frozen_render": r.get("request_sha256") == want,
         "state_recorded": (r.get("state") or {}).get("kind") in ("before_first_write", "last_turn"),
         "calls_recorded": set(r.get("calls") or {}) == set(R.CALLS),
         "length_cut": o.get("ended") == "truncated" and bool(steps) and steps[-1].get("finish") == "length"}
    p["ok"] = (not p["error"] and bash_ok and (p["acted"] or p["length_cut"]) and unc <= 0.10
               and p["measures_recorded"] and p["fact_recorded"] and p["fact_in_task"]
               and p["request_is_the_frozen_render"] and p["state_recorded"] and p["calls_recorded"])
    return p


def smoke_ok(per: dict) -> bool:
    return all(p["ok"] for p in per.values()) and any(p["acted"] for p in per.values())


def stage_smoke(out: Path, dry: bool, session: int, shell: str | None = None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    fr = PC.frozen_ok(FROZEN, GPC)
    if not fr["ok"]:
        raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")
    renders = json.loads(R.RENDERS.read_text())
    bad = R.check_messages(renders)
    if bad:
        raise SystemExit(f"BAIL: the first requests differ from the renders record: {bad[:4]}")
    rows = smoke_rows(session)
    stage_loops(out, dry, session, only=rows, shell=shell, concurrency=1)
    f, ft, _ = _paths(out)
    got = {r["loop_id"]: r for r in map(json.loads, f.read_text().splitlines())}
    texts = {t["loop_id"]: t for t in map(json.loads, ft.read_text().splitlines())} if ft.exists() else {}
    per = {r["id"]: smoke_row(got.get(r["id"], {}), texts.get(r["id"], {}),
                              renders["cells"][f"{r['family']}|{r['version']}"]["messages_sha256"]) for r in rows}
    res = {"smoke_ok": smoke_ok(per), "session": session, "shell": shell, "frozen": fr, "loops": per}
    (out / SUB / "smoke.json").write_text(json.dumps(res))
    print(">> c2 n review smoke:", json.dumps(res), flush=True)
    if not res["smoke_ok"]:
        raise SystemExit("BAIL: the smoke failed (see review/loops.jsonl)")
    return res


def projection(remaining: int, now: float, deadline: float | None) -> dict:
    """The session's remaining loops and their five calls each at the measured rates (A100-h at 32 at once, i.e.
    wall hours), against the cut."""
    need_h = remaining * (LOOP_H + len(R.CALLS) * CALL_H)
    end = now + need_h * 3600
    ok = deadline is None or end <= deadline
    return {"remaining_loops": remaining, "projected_hours": round(need_h, 3),
            "hours_to_the_cut": None if deadline is None else round((deadline - now) / 3600, 3), "ok": ok}


def stage_project(out: Path, session: int) -> dict:
    f, _, _ = _paths(out)
    rem = len([r for r in R.frozen_schedule(session) if r["id"] not in _done(f)])
    rec = projection(rem, time.time(), PC.deadline())
    (out / SUB / "projection.json").write_text(json.dumps(rec))
    print(">> c2 n review projection:", json.dumps(rec), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: the session's remaining work does not fit before the cut at the measured rates")
    return rec


def stage_renders(tokenizer: Path | None) -> dict:
    if tokenizer is None:
        from huggingface_hub import snapshot_download

        tokenizer = Path(snapshot_download("Qwen/Qwen3.8-27B", revision=R.SNAPSHOT,
                                           allow_patterns=["tokenizer*", "chat_template.jinja", "*.json", "*.txt"]))
    r = R.check_renders(tokenizer)
    print(">> c2 n review renders:", json.dumps(r), flush=True)
    if not r["ok"]:
        raise SystemExit("BAIL: the renders differ from data/c2_n_review_renders_v1.json")
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["renders", "smoke", "project", "loops", "prep", "judge", "gate", "read", "bank",
                             "reach"])
    ap.add_argument("--out", type=Path, required=True, help="a session's directory; on the Mac the read's directory")
    ap.add_argument("--session", type=int, choices=[1, 2], default=None)
    ap.add_argument("--runs", type=Path, nargs="*", default=None, help="the sessions' directories (the Mac's stages)")
    ap.add_argument("--part", choices=["plants", "subject"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stand-in", action="store_true", help="the dry run's stand-in reader (no model)")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    shell = a.shell or ("emulator" if a.dry_run else "sandbox")
    session = a.session or int(os.environ.get("CST_SESSION") or 0) or None
    if a.stage == "renders":
        if a.dry_run:
            print(">> c2 n review renders: skipped in the dry run (checked on the Mac and on the pod)")
            return
        stage_renders(a.tokenizer)
    elif a.stage == "smoke":
        stage_smoke(a.out, a.dry_run, session, shell)
    elif a.stage == "project":
        stage_project(a.out, session)
    elif a.stage == "loops":
        stage_loops(a.out, a.dry_run, session, shell=shell)
    else:
        import z_c2_n_review_read as RD

        RD.cli(a.stage, a.out, a.runs, a.part, a.stand_in, a.tokenizer)


if __name__ == "__main__":
    main()
