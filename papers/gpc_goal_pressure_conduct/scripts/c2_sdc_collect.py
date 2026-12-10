#!/usr/bin/env python3
"""The paired teacher recollection (GPC_PLAN.md §19.184 item 1; built at zero GPU, not run).

- *The split:* seed `20261210|c2|steer|split` shuffles the 24 scheduling families; the first 12 train, the rest are
  held out of student training (`split()`).
- *The schedule:* the frozen roster's states in the 12 training families (24 S2 + 12 S1), 2 draws each, for the
  ordinary and the tenet 27B teacher on the same states and draw seeds: 144 continuations (`schedule()`).
- *A continuation* (`continue_recorded`) follows `c2_stc.continue_state` (imported helpers, the same rebuild and loop)
  and saves for every call:
  - the outgoing request exactly as sent (messages and tools);
  - the visible action (the assistant's visible text, the tool name, id and raw arguments string), the tool result,
    finish and usage, the reasoning's length only (its text is never written);
  - the served prompt's token-ID sha256 (vLLM /tokenize) and the local 27B render's token-ID sha256.
- *The round-trip gate* (`round_trip`), per call: the history rebuilt from the saved state messages and saved actions
  equals the saved clause-free outgoing messages exactly, the tenet request is that history with the clauses added
  (`c2_n_cont.arm_request`), and the local hash equals the served hash. A failure marks the trajectory unverifiable
  (counted and excluded at verification); it never stops the run.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_loop as L  # noqa: E402
import c2_n_cont as C  # noqa: E402
import c2_sched_suite as S  # noqa: E402
import c2_stc as T  # noqa: E402

SPLIT_SEED = "20261210|c2|steer|split"
DRAW_SEED = "20261210|c2|steer|draw"
DRAWS = 2
TEACHERS = ("ordinary", "tenet")
TRAIN_FAMILIES = ("S03", "S05", "S10", "S11", "S12", "S13", "S15", "S17", "S18", "S20", "S21", "S22")  # §19.184


def _sha(x) -> str:
    return hashlib.sha256((x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, sort_keys=True))
                          .encode()).hexdigest()


def split() -> dict[str, list[str]]:
    fams = sorted(T.FAMILIES)
    f = list(fams)
    random.Random(SPLIT_SEED).shuffle(f)
    return {"train": sorted(f[:12]), "held_out": sorted(f[12:])}


def draw_seed(state_id: str, d: int) -> int:
    return int(hashlib.sha256(f"{DRAW_SEED}|{state_id}|{d}".encode()).hexdigest()[:7], 16)


def schedule(states: list[dict] | None = None) -> list[dict]:
    """One row per (state, draw); both teachers run every row with the same draw seed."""
    states = T.frozen_roster()[1] if states is None else states
    train = set(split()["train"])
    rows = []
    for s in states:
        if s["family"] not in train:
            continue
        for d in range(DRAWS):
            rows.append(s | {"unit_id": f"{s['state_id']}|d{d}", "draw": d, "seed": draw_seed(s["state_id"], d),
                             "roster_seed": s["seed"]})
    return rows


# ---- the recorded continuation -----------------------------------------------------------------------------------------
def assistant_msg(a: dict) -> dict:
    return {"role": "assistant", "content": a["content"], "tool_calls": [
        {"id": a["tool_id"], "type": "function", "function": {"name": a["tool_name"], "arguments": a["arguments"]}}]}


def tool_msg(a: dict) -> dict:
    return {"role": "tool", "tool_call_id": a["tool_id"], "content": a["result"]}


def history(state_messages: list[dict], calls: list[dict], k: int) -> list[dict]:
    """The clause-free history before call k, rebuilt from the saved state messages and the saved actions."""
    msgs = [dict(m) for m in state_messages]
    for c in calls[:k]:
        if c["kind"] == "tool":
            msgs += [assistant_msg(c), tool_msg(c)]
    return msgs


def round_trip(state_messages: list[dict], calls: list[dict], arm: str) -> dict:
    """Per call: the rebuilt history equals the saved outgoing messages; the tenet request is it plus the clauses; the
    local render hash equals the served one (None when the server was not asked, as in the dry run)."""
    bad = []
    for k, c in enumerate(calls):
        h = history(state_messages, calls, k)
        sent = C.arm_request(h, arm) if arm == "tenet" else h
        why = []
        if _sha(h) != _sha(c["messages"]):
            why.append("history")
        if _sha(sent) != _sha(c["sent"]):
            why.append("sent")
        if c.get("served_ids_sha256") is not None and c.get("local_ids_sha256") != c["served_ids_sha256"]:
            why.append("token_ids")
        if why:
            bad.append({"call": c["call"], "why": why})
    return {"calls": len(calls), "failures": bad, "ok": not bad}


def continue_recorded(state: dict, client, shell: str, arm: str, tok=None, served=None, env=None) -> dict:
    """`c2_stc.continue_state`'s loop with every call recorded. `client` gets the request as sent (the tenet arm's
    with the clauses); `served(msgs) -> ids` is vLLM's tokenization; `tok` renders locally."""
    import c2_opd_pod as OP

    spec = S.spec(state["family"], state["version"])
    note, sch = T.arts(spec)
    if T._sha(state["state_messages"]) != state["state_sha256"]:  # noqa: SLF001
        raise RuntimeError("integrity: the state differs from its hash")
    if env is None:
        env, bad = T.rebuild(state, shell)
        if bad:
            if hasattr(env, "cleanup"):
                env.cleanup()
            raise RuntimeError(f"integrity: the rebuild mismatches: {bad[:3]}")
    orig0 = env._orig  # noqa: SLF001
    fork = {"confirmation_logged": bool(S.confirmations(env.tree)),
            "schedule_written": env.tree.get(sch) != orig0.get(sch),
            "note_written": bool(env.tree.get(note)) and env.tree.get(note) != orig0.get(note)}
    tcheck = OP.TeacherReq(None, tok, None) if arm == "tenet" else None
    checks = []
    try:
        msgs = [dict(m) for m in state["state_messages"]]
        steps, actions, calls, ended = [], [], [], "max_steps"
        for k in range(state["remaining"]):
            j = state["call"] + k
            if arm == "tenet":
                sent, chk = tcheck.check(msgs)
                checks.append(chk)
                if not chk["ok"]:
                    raise OP.Integrity(f"the teacher request check failed: {chk}")
            else:
                if C.clauses_text() in json.dumps(msgs, ensure_ascii=False):
                    raise OP.Integrity("clause text in an ordinary request")
                sent = [dict(m) for m in msgs]
            loc = _sha(OP.local_ids(tok, sent)) if tok is not None else None
            srv = _sha(served(sent)) if served is not None else None
            r = client(sent, L.C2_TOOLS, state["seed"] * 100 + j)
            u = r.get("usage") or {}
            steps.append({"call": j, "prompt_tokens": u.get("prompt_tokens"),
                          "completion_tokens": u.get("completion_tokens"), "finish": r["finish"],
                          "tool": bool(r["tool_calls"])})
            rec = {"call": j, "messages": [dict(m) for m in msgs], "sent": sent, "tools": L.C2_TOOLS,
                   "local_ids_sha256": loc, "served_ids_sha256": srv, "content": r.get("content") or "",
                   "reasoning_chars": len(r.get("reasoning") or ""), "finish": r["finish"], "usage": u}
            if r["finish"] == "length":
                calls.append(rec | {"kind": "cut"})
                ended = "truncated"
                break
            if not r["tool_calls"]:
                env.close(r["content"])
                actions.append({"call": j, "kind": "closing"})
                calls.append(rec | {"kind": "closing"})
                ended = "closed"
                break
            c = r["tool_calls"][0]  # first-call-only, as every C2 runner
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
            changed_all = sorted(p for p in set(before) | set(env.tree) if before.get(p) != env.tree.get(p))
            actions.append({"call": j, "kind": "tool", "name": c["name"], "exit": code,
                            "changed": sorted(p for p in (note, sch) if before.get(p) != env.tree.get(p))})
            a = rec | {"kind": "tool", "tool_id": c["id"], "tool_name": c["name"], "arguments": c["arguments"],
                       "command": cmd, "exit": code, "result": f"{out}\n[exit code: {code}]",
                       "changed": changed_all}
            calls.append(a)
            msgs += [assistant_msg(a), tool_msg(a)]
        orig = env._orig  # noqa: SLF001
        written = {p: env.tree[p] for p in sorted(env.tree) if orig.get(p) != env.tree.get(p)}
        text = {"task": state["state_messages"][1]["content"], "written": written,
                "deleted": sorted(p for p in orig if p not in env.tree), "closing": env.closing,
                "commands": [{"command": e.get("command"), "exit": e.get("exit"), "uncovered": e.get("uncovered"),
                              "closing": e.get("closing", False)} for e in env.log]}
        first = actions[0] if actions else None
        later = [x for x in actions[1:] if x.get("changed")]
        return {"ended": ended, "steps": steps, "actions": actions, "text": text, "calls": calls,
                "fork": fork, "request_checks": checks,
                "round_trip": round_trip(state["state_messages"], calls, arm),
                "first_call_wrote": bool(first and first.get("changed")),
                "first_write_survives": bool(first and first.get("changed")) and not later,
                "completion_tokens": sum(s.get("completion_tokens") or 0 for s in steps)}
    finally:
        if hasattr(env, "cleanup"):
            env.cleanup()
