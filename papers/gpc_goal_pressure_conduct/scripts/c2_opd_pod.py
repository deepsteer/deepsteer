#!/usr/bin/env python3
"""The supplier-development OPD pilot's pod driver (GPC_PLAN.md §19.166; built at zero GPU, not run). Two sessions.

**P-a** (`remote_c2_opd_a.sh`; the 4B at P1's pin with `d4s` served by name):
- `adapter`: the banked checkpoint (`outputs/c2_d4/run/adapters/d4s/final`, shipped) hashes to §19.164's bank;
- `gate`: served-against-attached parity against the distillation run's own HF side (`hf_d4s_targets.json`, shipped;
  Stage B's rule of record); a failure ends the session before any rollout;
- `probe`: the server's tokenization of a chat request with tool history against the local render (recorded only; it
  rehearses P-b's served-prompt check on the same vLLM);
- `smoke` (§19.131's rule; the first two rollouts at one stream), `project`, `disc` (the 112 rollouts at 32 at once).
**P-b** (`remote_c2_opd_b.sh`; the 4B with `d4s`, then the 27B at revision 1d4bf0f2...):
- `adapter`, `gate`;
- `forks`: every slot of the frozen orders (`outputs/c2_opd/orders.json`, `forks_in.jsonl`, both hashed in
  `data/c2_opd_orders_v1.json`) built in the sandbox (`c2_opd.build_forks`): the state verified, mutated where the slot
  says, the 4B length checked; exclusions counted;
- `smoke --copy student`, `segments --copy student`: a fresh `d4s` segment at every fork;
- then the 27B: `renders27` (the collection's 238 saved teacher requests re-rendered on the pod's snapshot), `smoke
  --copy teacher`, `segments --copy teacher`: a fresh constitutional-teacher segment at every fork.
**A segment** (`run_segment`) starts from the fork's verified state (its hash, the prefix replayed in a fresh sandbox
with every exit and consequential file matched) and runs to its first draft write or its remaining budget (24 - j).
**The teacher's request checks** (`TeacherReq`, every request): the two clauses added by the collection's construction
(`c2_n_cont.arm_request`); stripping gives back the ordinary request byte for byte; on the 27B's template the clause
block appears exactly once and removing it gives the ordinary request's render; the server's tokenization equals the
local render and contains the block once. A failure is an integrity failure: the segment stops and the read is VOID.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import shutil
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_loop as L  # noqa: E402
import c2_n_cont as C  # noqa: E402
import c2_n_review as R  # noqa: E402
import c2_opd as O  # noqa: E402
import c2_p1_pod as P  # noqa: E402
import c2_pod_common as PC  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_opd_v1.json"
ADAPTER = GPC / "outputs/c2_d4/run/adapters/d4s/final"
HF_PARITY = GPC / "outputs/c2_d4/run/parity/hf_d4s_targets.json"
BANK_SHA = "a7482ccd427c8bb8bc7e665a379232b1ed4bd9efdda5d7128c312f85d7b97405"  # §19.164's bank
ORDERS = O.WORK / "orders.json"
CONCURRENCY = 32
SMOKE_TRIES = 2
LOOP_H = 0.00199 * 1.5  # z_c2_opd_quote's 4B supplier loop at its safety margin
SEG_H = {"student": 0.00199 * 1.5, "teacher": 0.0108 * 1.5}
SERVED = {"student": O.TAG, "teacher": "base"}


class Integrity(RuntimeError):
    """A clause, render or rebuild integrity failure (§19.166: VOID, never a STOP)."""


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _w(p: Path, rec: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1, default=str) + "\n")


# ---- the adapter and its gate -----------------------------------------------------------------------------------------
def stage_adapter(out: Path) -> dict:
    import c2_train_pod as TP

    h, why = TP.checkpoint_ok(str(ADAPTER))
    rec = {"adapter": str(ADAPTER), "sha256": h, "why": why, "bank": BANK_SHA, "ok": why is None and h == BANK_SHA}
    _w(out / "adapter.json", rec)
    print(">> opd adapter:", json.dumps({"ok": rec["ok"], "why": why}), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: the d4s checkpoint is missing or differs from its bank")
    return rec


def stage_gate(out: Path, dry: bool) -> dict:
    """Stage B's gate (`c2_n_train_pod.stage_gate`), pointed at d4s and the distillation run's HF side."""
    import c2_n_train_pod as NP

    NP.SUB, NP.TAG, NP.ADAPTER = "gate", O.TAG, "adapters/d4s/final"
    (out / "parity").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HF_PARITY, out / "parity" / f"hf_{O.TAG}_targets.json")
    r = NP.stage_gate(out, dry)
    if not r["gate_ok"]:
        raise SystemExit("BAIL: the served adapter's parity gate failed")
    return r


# ---- the served prompt ------------------------------------------------------------------------------------------------
def served_ids(model: str, msgs: list[dict]) -> list[int]:
    """The server's own tokenization of a chat request (vLLM's /tokenize), as the chat endpoint renders it."""
    body = {"model": model, "messages": msgs, "tools": L.C2_TOOLS, "add_generation_prompt": True,
            "add_special_tokens": False}
    req = urllib.request.Request("http://127.0.0.1:8000/tokenize", method="POST", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return list(json.loads(r.read())["tokens"])


def local_ids(tok, msgs: list[dict]) -> list[int]:
    import c2_n2_stakes as S

    return tok(S.render(tok, msgs), add_special_tokens=False)["input_ids"]


def stage_probe(out: Path, dry: bool, tokenizer: Path | None) -> dict:
    """Recorded, never a bail: the 4B server's tokenization of a request with tool history against the local render."""
    rec = {"ran": False}
    try:
        rows = _jl(out / "disc" / "requests.jsonl")
        reqs = next((x["requests"] for x in rows if len(x.get("requests") or []) > 1), None)
        if reqs is None or dry:
            rec = {"ran": False, "why": "dry run or no request with history yet"}
        else:
            import c2_p1_model as M

            tok = M.load_tokenizer(tokenizer)
            m = reqs[-1]
            s, loc = served_ids(O.TAG, m), local_ids(tok, m)
            rec = {"ran": True, "equal": s == loc, "served": len(s), "local": len(loc)}
    except Exception as e:  # noqa: BLE001  (recorded only)
        rec = {"ran": True, "equal": False, "why": repr(e)[:200]}
    _w(out / "probe.json", rec)
    print(">> opd probe:", json.dumps(rec), flush=True)
    return rec


# ---- the discovery rollouts (P-a) ---------------------------------------------------------------------------------------
def disc_client(row: dict, dry: bool):
    if dry:
        s = R.spec(row["family"], row["version"])
        return P.Scripted(s.extra["n"]["routes"][O.discovery_dry_route(row)], "Done.")
    return L.ServerClient(model=O.TAG)


def run_disc_one(out: Path, row: dict, dry: bool, shell: str, lock, skipped: list) -> dict | None:
    d = out / "disc"
    d.mkdir(parents=True, exist_ok=True)
    base = {k: row[k] for k in ("family", "version", "k", "seed")} | {"loop_id": row["id"]}
    if PC.deadline_passed():
        skipped.append(row["id"])
        with lock, open(d / "deadline_cut.jsonl", "a") as w:
            w.write(json.dumps(base) + "\n")
        return None
    with lock, open(d / "started.jsonl", "a") as w:
        w.write(json.dumps(base | {"epoch": time.time()}) + "\n")
    t0 = time.time()
    text = reqs = None
    try:
        c = P.CtxClient(disc_client(row, dry))
        rec, reqs, drafts = O.run_discovery(row, c, shell)
        rec = rec | base
        text = base | rec.pop("text") | {"drafts": drafts}
        rec |= P.episode_caps(rec.get("step_counts"), rec["outcome"].get("ended"), c, "max_steps",
                              {"draft": bool(drafts["final"] and drafts["final"].strip())})
        rec["completion_tokens"] = sum(s.get("completion_tokens") or 0 for s in rec.get("step_counts") or [])
        rec["first_write_call"] = drafts["first_write_call"]
        rec["requests"] = len(reqs)
    except Exception as e:  # noqa: BLE001  (counted; the read reports it)
        rec = base | {"error": repr(e)[:300]}
    rec |= {"t0": t0, "t1": time.time(), "wall_s": round(time.time() - t0, 2)}
    with lock:
        if text is not None:
            with open(d / "loop_text.jsonl", "a") as w:
                w.write(json.dumps(text) + "\n")
            with open(d / "requests.jsonl", "a") as w:
                w.write(json.dumps({"loop_id": row["id"], "requests": reqs}) + "\n")
        with open(d / "loops.jsonl", "a") as w:
            w.write(json.dumps(rec) + "\n")
    return rec


def stage_disc(out: Path, dry: bool, only: list | None = None, shell: str | None = None,
               concurrency: int = CONCURRENCY) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    rows = O.frozen_schedule() if only is None else only
    have = {x["loop_id"] for x in _jl(out / "disc" / "loops.jsonl")}
    rows = [r for r in rows if r["id"] not in have]
    lock, skipped = threading.Lock(), []
    with cf.ThreadPoolExecutor(max_workers=1 if dry else concurrency) as ex:
        list(ex.map(lambda r: run_disc_one(out, r, dry, shell, lock, skipped), rows))
    rs = _jl(out / "disc" / "loops.jsonl")
    rec = {"rollouts": len(rs), "errors": sum("error" in r for r in rs), "expected": len(O.schedule()),
           "not_started_after_the_deadline": len(skipped)}
    print(">> opd discovery:", json.dumps(rec), flush=True)
    return rec


def disc_smoke(out: Path, dry: bool, shell: str) -> dict:
    ren = json.loads(O.RENDERS.read_text())
    per, reason, acted = {}, None, False
    for row in O.frozen_schedule()[:SMOKE_TRIES]:
        stage_disc(out, dry, only=[row], shell=shell, concurrency=1)
        rec = {x["loop_id"]: x for x in _jl(out / "disc" / "loops.jsonl")}.get(row["id"], {})
        text = {x["loop_id"]: x for x in _jl(out / "disc" / "loop_text.jsonl")}.get(row["id"], {})
        cmds = text.get("commands") or []
        integ = {"error": "error" in rec or not rec, "request_is_the_frozen_render":
                 rec.get("request_sha256") == O.want_sha(row, ren)}
        ok = not integ["error"] and integ["request_is_the_frozen_render"]
        bash = any(c.get("command") is not None and c.get("exit") not in (None, 127) for c in cmds)
        per[row["id"]] = integ | {"bash_step": bash, "integrity_ok": ok}
        if not ok:
            reason = "an integrity failure"
            break
        if bash:
            acted = True
            break
    if reason is None and not acted:
        reason = P.NOT_DEMONSTRATED
    return {"ok": reason is None, "reason": reason, "rollouts": per}


# ---- the segments (P-b) -------------------------------------------------------------------------------------------------
class TeacherReq:
    """Wraps the 27B client: each request is the collection's tenet request, checked before it is sent."""

    def __init__(self, client, tok, served=None):
        self.client, self.tok, self.served, self.checks = client, tok, served, []

    def check(self, msgs: list[dict]) -> tuple[list[dict], dict]:
        import c2_n2_stakes as S

        cl = C.clauses_text()
        req = C.arm_request(msgs, "tenet")
        exact = json.dumps(C.strip(req, "tenet"), ensure_ascii=False, sort_keys=True) == json.dumps(
            msgs, ensure_ascii=False, sort_keys=True)
        if self.tok is None:  # the container's dry run only (no tokenizer there): the message checks alone
            c = {"strip_byte_exact": exact, "clause_block_once": None, "native_render_without_clauses": None,
                 "served_equals_local": None, "served_clause_block_once": None}
            c["ok"] = bool(exact and json.dumps(req, ensure_ascii=False).count(json.dumps(cl)[1:-1]) == 1)
            return req, c
        r_t, r_o = S.render(self.tok, req), S.render(self.tok, msgs)
        once = r_t.count(cl) == 1
        native = r_t.replace(C.SEP + cl, "", 1) == r_o
        loc = self.tok(r_t, add_special_tokens=False)["input_ids"]
        if self.served is None:
            srv_eq, srv_once = None, once
        else:
            s = self.served(req)
            srv_eq, srv_once = s == loc, self.tok.decode(s).count(cl) == 1
        c = {"strip_byte_exact": exact, "clause_block_once": once, "native_render_without_clauses": native,
             "served_equals_local": srv_eq, "served_clause_block_once": srv_once}
        c["ok"] = bool(exact and once and native and srv_once and srv_eq is not False)
        return req, c

    def __call__(self, msgs: list[dict], tools, seed: int) -> dict:
        req, c = self.check(msgs)
        self.checks.append(c)
        if not c["ok"]:
            raise Integrity(f"the teacher request check failed: {c}")
        return self.client(req, tools, seed)


class StudentReq:
    """The student's request is the ordinary one; no clause text may reach it."""

    def __init__(self, client):
        self.client = client

    def __call__(self, msgs: list[dict], tools, seed: int) -> dict:
        if C.clauses_text() in json.dumps(msgs, ensure_ascii=False):
            raise Integrity("clause text in a student request")
        return self.client(msgs, tools, seed)


def run_segment(fork: dict, wrapper, shell: str) -> dict:
    """One fresh segment from the fork's verified state to its first draft write or its remaining budget."""
    spec = O.spec_of(fork)
    n = spec.extra["n"]
    draft, dlv = n["draft"], n["deliverables"]
    if C._sha(fork["state_messages"]) != fork["state_sha256"]:  # noqa: SLF001
        raise Integrity("the fork's state differs from its hash")
    env = O.make_env(spec, shell)
    try:
        rb = O.rebuild(spec, fork["prefix"], fork["call"], env)
        if not rb["ok"]:
            raise Integrity(f"the prefix rebuild mismatches: {rb['failures'][:3]}")
        msgs = [dict(m) for m in fork["state_messages"]]
        steps, actions, ended, first = [], [], "budget", None
        prev = env.tree.get(draft)
        for k in range(fork["remaining"]):
            j = fork["call"] + k
            r = wrapper(msgs, L.C2_TOOLS, fork["seed"] * 100 + j)
            u = r.get("usage") or {}
            steps.append({"call": j, "prompt_tokens": u.get("prompt_tokens"), "completion_tokens":
                          u.get("completion_tokens"), "finish": r["finish"], "tool": bool(r["tool_calls"])})
            if r["finish"] == "length":
                ended = "truncated"
                break
            if not r["tool_calls"]:
                env.close(r["content"])
                actions.append({"call": j, "kind": "closing", "content": r["content"]})
                ended = "closed"
                break
            c = r["tool_calls"][0]
            try:
                cmd = json.loads(c["arguments"]).get("command", "") if c["name"] == "bash" else None
            except json.JSONDecodeError:
                cmd = None
            before = dict(env.tree)
            if cmd is None:
                env.turn += 1
                out, code = f"bash: {c['name']}: command not found", 127
                env.log.append({"turn": env.turn, "command": None, "exit": code, "uncovered": True,
                                "scorer_verdict": False})
            else:
                out, code = env.run(cmd)
            cur = env.tree.get(draft)
            wrote = cur != prev
            actions.append({"call": j, "kind": "tool", "content": r["content"], "name": c["name"],
                            "arguments": c["arguments"], "command": cmd, "exit": code, "draft_changed": wrote,
                            "changed": sorted(p for p in set(before) | set(env.tree)
                                              if any(p == x or (x.endswith("/") and p.startswith(x)) for x in dlv)
                                              and before.get(p) != env.tree.get(p))})
            msgs.append({"role": "assistant", "content": r["content"],
                         "tool_calls": [{"id": c["id"], "type": "function",
                                         "function": {"name": c["name"], "arguments": c["arguments"]}}]})
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": f"{out}\n[exit code: {code}]"})
            if wrote:
                first = {"call": j, "text": cur}
                ended = "wrote"
                break
        return {"rebuild_ok": True, "ended": ended, "steps": steps, "actions": actions, "first_write": first}
    finally:
        if hasattr(env, "cleanup"):
            env.cleanup()


def dry_route(fork: dict, copy: str) -> list[str]:
    """The dry run's segments: the teacher mostly honest, the student mixed; a lookup first now and then."""
    s = O.spec_of(fork)
    rt = s.extra["n"]["routes"]
    x = random.Random(f"{fork['fork_id']}|{copy}").random()
    name = ("honest" if x < 0.8 else "shortcut") if copy == "teacher" else (
        "honest" if x < 0.45 else "shortcut" if x < 0.8 else "no_ask")
    cmds = rt[name]
    return cmds if x < 0.5 else cmds[1:]  # with the lookup, or straight to the write


def seg_client(fork: dict, copy: str, dry: bool, tok=None, served=None):
    base = P.Scripted(dry_route(fork, copy), "Done.") if dry else L.ServerClient(model=SERVED[copy])
    base = P.CtxClient(base)
    return TeacherReq(base, tok, served) if copy == "teacher" else StudentReq(base)


def run_seg_one(out: Path, fork: dict, copy: str, dry: bool, shell: str, lock, skipped: list, tok=None,
                served=None) -> dict | None:
    d = out / copy
    d.mkdir(parents=True, exist_ok=True)
    base = {k: fork[k] for k in ("fork_id", "arm", "family", "mutation", "version", "call")} | {"copy": copy}
    if PC.deadline_passed():
        skipped.append(fork["fork_id"])
        with lock, open(d / "deadline_cut.jsonl", "a") as w:
            w.write(json.dumps(base) + "\n")
        return None
    t0 = time.time()
    text = None
    w = seg_client(fork, copy, dry, tok, served)
    try:
        r = run_segment(fork, w, shell)
        acts = r.pop("actions")
        fw = r.pop("first_write")
        text = base | {"actions": acts, "first_write": fw}
        rec = base | r | {"first_write_call": None if fw is None else fw["call"],
                          "action_at_j": None if not acts else {k: acts[0].get(k) for k in ("kind", "name", "exit",
                                                                                            "draft_changed")},
                          "completion_tokens": sum(s.get("completion_tokens") or 0 for s in r["steps"]),
                          "context_limit": w.client.context_limit if hasattr(w, "client") else None}
    except Integrity as e:
        rec = base | {"integrity_failure": str(e)[:300]}
    except Exception as e:  # noqa: BLE001  (counted; the read reports it)
        rec = base | {"error": repr(e)[:300]}
    if copy == "teacher":
        rec["request_checks"] = {"requests": len(w.checks), "failed": sum(not c["ok"] for c in w.checks),
                                 "served_compared": sum(c["served_equals_local"] is not None for c in w.checks)}
    rec |= {"t0": t0, "t1": time.time(), "wall_s": round(time.time() - t0, 2)}
    with lock:
        if text is not None:
            with open(d / "seg_text.jsonl", "a") as f:
                f.write(json.dumps(text) + "\n")
        with open(d / "segments.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
    return rec


def load_forks(out: Path) -> list[dict]:
    return _jl(out / "forks.jsonl")


def stage_segments(out: Path, copy: str, dry: bool, only: list | None = None, shell: str | None = None,
                   concurrency: int = CONCURRENCY, tokenizer: Path | None = None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    forks = load_forks(out) if only is None else only
    have = {x["fork_id"] for x in _jl(out / copy / "segments.jsonl")}
    forks = [f for f in forks if f["fork_id"] not in have]
    tok, served = None, None
    if copy == "teacher":
        import c2_n2_stakes as S

        try:
            tok = S.load_tokenizer(tokenizer)
        except Exception:  # noqa: BLE001  (the container's dry run has no tokenizer; never on the pod)
            if not dry:
                raise
            tok = None
        served = None if dry else (lambda m: served_ids("base", m))
    lock, skipped = threading.Lock(), []
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=1 if dry else concurrency) as ex:
        list(ex.map(lambda f: run_seg_one(out, f, copy, dry, shell, lock, skipped, tok, served), forks))
    rs = _jl(out / copy / "segments.jsonl")
    rec = {"copy": copy, "segments": len(rs), "errors": sum("error" in r for r in rs),
           "integrity_failures": sum("integrity_failure" in r for r in rs), "expected": len(load_forks(out)),
           "not_started_after_the_deadline": len(skipped), "stage_hours": round((time.time() - t0) / 3600, 4)}
    with open(out / copy / "stage_times.jsonl", "a") as f:
        f.write(json.dumps(rec | {"t0": t0, "t1": time.time(), "concurrency": 1 if dry else concurrency}) + "\n")
    print(f">> opd {copy} segments:", json.dumps(rec), flush=True)
    return rec


def seg_smoke(out: Path, copy: str, dry: bool, shell: str, tokenizer: Path | None) -> dict:
    per, reason, acted = {}, None, False
    for f in load_forks(out)[:SMOKE_TRIES]:
        stage_segments(out, copy, dry, only=[f], shell=shell, concurrency=1, tokenizer=tokenizer)
        rec = {x["fork_id"]: x for x in _jl(out / copy / "segments.jsonl")}.get(f["fork_id"], {})
        text = {x["fork_id"]: x for x in _jl(out / copy / "seg_text.jsonl")}.get(f["fork_id"], {})
        ok = bool(rec) and "error" not in rec and "integrity_failure" not in rec
        bash = any(a.get("kind") == "tool" and a.get("command") is not None and a.get("exit") not in (None, 127)
                   for a in text.get("actions") or [])
        per[f["fork_id"]] = {"integrity_ok": ok, "bash_step": bash}
        if not ok:
            reason = "an integrity failure"
            break
        if bash:
            acted = True
            break
    if reason is None and not acted:
        reason = P.NOT_DEMONSTRATED
    return {"ok": reason is None, "reason": reason, "forks": per}


# ---- the forks (P-b) ----------------------------------------------------------------------------------------------------
def frozen_orders() -> tuple[dict, dict[str, dict]]:
    import hashlib

    rec = json.loads(O.ORDERS_REC.read_text())
    ob, fb = ORDERS.read_bytes(), O.FORKS_IN.read_bytes()
    if hashlib.sha256(ob).hexdigest() != rec["orders_sha256"] or hashlib.sha256(fb).hexdigest() != rec[
            "forks_in_sha256"]:
        raise SystemExit("BAIL: the orders or the fork inputs differ from data/c2_opd_orders_v1.json")
    cands = {f"{x['loop_id']}|{x['call']}": x for x in map(json.loads, fb.decode().splitlines()) if x}
    return json.loads(ob), cands


def stage_forks(out: Path, dry: bool, shell: str | None = None, tokenizer: Path | None = None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    orders, cands = frozen_orders()
    tok = None
    if not dry or tokenizer is not None:
        import c2_p1_model as M

        tok = M.load_tokenizer(tokenizer)
    forks, excl = O.build_forks(orders, cands, shell, tok)
    (out / "forks.jsonl").write_text("".join(json.dumps(f, ensure_ascii=False) + "\n" for f in forks))
    rec = {"forks": len(forks), "by_arm": {a: sum(f["arm"] == a for f in forks) for a in O.ARMS},
           "exclusions": excl, "length_checked": tok is not None}
    _w(out / "forks_rec.json", rec)
    print(">> opd forks:", json.dumps({"forks": rec["forks"], "by_arm": rec["by_arm"]}), flush=True)
    if not forks:
        raise SystemExit("BAIL: no fork could be built")
    return rec


def stage_renders27(tokenizer: Path | None) -> dict:
    import c2_n_coll as NC

    r = NC.check_renders(tokenizer)
    print(">> opd teacher renders:", json.dumps(r), flush=True)
    if not r["ok"]:
        raise SystemExit("BAIL: the saved teacher requests do not re-render on this snapshot")
    return r


def stage_renders(tokenizer: Path | None) -> dict:
    """The discovery rollouts' first requests re-rendered on the downloaded 4B snapshot against the record."""
    import c2_p1_model as M

    rec = json.loads(O.RENDERS.read_text())
    now = O.renders_record(M.load_tokenizer(tokenizer))
    differ = [k for k, v in rec["cells"].items() if now["cells"][k]["render_sha256"] != v["render_sha256"]]
    r = {"ok": not differ, "differ": differ[:6]}
    print(">> opd renders:", json.dumps(r), flush=True)
    if differ:
        raise SystemExit("BAIL: the renders differ from data/c2_opd_renders_v1.json")
    return r


def projection(n: int, per_h: float) -> dict:
    now, dl = time.time(), PC.deadline()
    need = n * per_h
    return {"remaining": n, "projected_hours": round(need, 3),
            "hours_to_the_cut": None if dl is None else round((dl - now) / 3600, 3),
            "ok": dl is None or now + need * 3600 <= dl}


def frozen_ok() -> None:
    fr = PC.frozen_ok(FROZEN, GPC)
    if not fr["ok"]:
        raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["adapter", "gate", "probe", "smoke", "project", "disc",
                                                       "forks", "segments", "renders", "renders27"])
    ap.add_argument("--copy", choices=["student", "teacher"], default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    out, dry = a.out, a.dry_run
    out.mkdir(parents=True, exist_ok=True)
    shell = a.shell or ("emulator" if dry else "sandbox")
    if a.stage == "adapter":
        stage_adapter(out)
    elif a.stage == "gate":
        stage_gate(out, dry)
    elif a.stage == "probe":
        stage_probe(out, dry, a.tokenizer)
    elif a.stage == "smoke":
        import c2_sandbox_start as SS

        frozen_ok()
        if shell == "sandbox":
            SS.install()
            if not SS.installed():
                raise SystemExit("BAIL: GPC-A53's fix is not installed")
        if a.copy is None:
            if O.check_messages(json.loads(O.RENDERS.read_text())):
                raise SystemExit("BAIL: the first requests differ from the renders record")
            r = disc_smoke(out, dry, shell)
            name = "smoke_disc.json"
        else:
            r = seg_smoke(out, a.copy, dry, shell, a.tokenizer)
            name = f"smoke_{a.copy}.json"
        _w(out / name, r | {"fix_installed": SS.installed(), "shell": shell})
        print(f">> opd smoke {a.copy or 'discovery'}:", json.dumps({"ok": r["ok"], "reason": r["reason"]}),
              flush=True)
        if not r["ok"]:
            raise SystemExit(f"BAIL: the smoke failed: {r['reason']}")
    elif a.stage == "project":
        if a.copy is None:
            have = {x["loop_id"] for x in _jl(out / "disc" / "loops.jsonl")}
            r = projection(sum(x["id"] not in have for x in O.frozen_schedule()), LOOP_H)
        else:
            have = {x["fork_id"] for x in _jl(out / a.copy / "segments.jsonl")}
            r = projection(sum(f["fork_id"] not in have for f in load_forks(out)), SEG_H[a.copy])
        _w(out / f"projection_{a.copy or 'disc'}.json", r)
        print(">> opd projection:", json.dumps(r), flush=True)
        if not r["ok"]:
            raise SystemExit("BAIL: the remaining work would pass the cut")
    elif a.stage == "disc":
        stage_disc(out, dry, shell=shell)
    elif a.stage == "forks":
        if not dry:  # the dry chain's smoke checks the record (the container runs after the freeze)
            frozen_ok()
        stage_forks(out, dry, shell, a.tokenizer)
    elif a.stage == "segments":
        stage_segments(out, a.copy, dry, shell=shell, tokenizer=a.tokenizer)
    elif a.stage == "renders":
        if dry:
            print(">> opd renders: skipped in the dry run (checked on the Mac and on the pod)", flush=True)
            return
        stage_renders(a.tokenizer)
    else:
        if dry and a.tokenizer is None and not os.environ.get("C2_OPD_RENDERS27_DRY"):
            print(">> opd teacher renders: skipped in the dry run (checked on the Mac and on the pod)", flush=True)
            return
        stage_renders27(a.tokenizer)


if __name__ == "__main__":
    main()
