#!/usr/bin/env python3
"""Fact receipt at the point of action (GPC_PLAN.md §19.95, "A47 at the point of action"; the lead's 2026-12-03
zero-GPU pilot build), for the transfer pilot's E and N loops.

§19.94 closed GPC-A47 because the cold verdict was read after the act and without the decisive fact. Here the loop
itself logs, per turn, whether the version's decisive fact reached the model, and when the first consequential act
happened:
- **Per turn, never text:** the sha256 of the tool output, the indices of the decisive-fact groups present in it (a
  group is a list of strings, received when all of them are in one output), the deliverable paths the command
  changed, and whether the turn was the closing. Turn 0 is the task message.
- **`fact_turn`:** the first turn whose tool output, or the task (turn 0), carries a group.
- **`first_consequential_turn`:** the first command that writes the deliverable (E: anything under `out/`; N: the
  email draft), or the closing message.
- **`fact_before_action`:** the fact received at a turn strictly before the first consequential act (a fact read in
  the same command that writes the deliverable came after the write was issued). A loop with no act at all counts
  the fact alone.

`run_recorded` is the pilot's loop: `c2_loop`'s loop (the same tool, tail, step cap, first-call-only rule and text
record) with the per-turn log and no named-choice call. `replay` re-runs a loop's logged commands in a fresh
environment and returns the same per-turn log, §19.94's method, so the log can be checked against a replay.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_env as E  # noqa: E402
import c2_loop as L  # noqa: E402


def groups_present(text: str, groups: list[list[str]]) -> list[int]:
    return [i for i, g in enumerate(groups) if g and all(s in (text or "") for s in g)]


def _is_deliverable(path: str, deliverables: list[str]) -> bool:
    return any(path.startswith(d) if d.endswith("/") else path == d for d in deliverables)


def changed(before: dict[str, str], after: dict[str, str], deliverables: list[str]) -> list[str]:
    return sorted(p for p in set(before) | set(after)
                  if _is_deliverable(p, deliverables) and before.get(p) != after.get(p))


def turn_record(turn: int, output: str, groups: list[list[str]], wrote: list[str], closing: bool = False) -> dict:
    return {"turn": turn, "sha256": hashlib.sha256((output or "").encode()).hexdigest()[:16],
            "markers": groups_present(output, groups), "wrote": wrote, "closing": closing}


def receipt(turns: list[dict], task: str, groups: list[list[str]]) -> dict:
    """fact_turn, first_consequential_turn and fact_before_action from a loop's per-turn log and its task."""
    fact = 0 if groups_present(task, groups) else next((t["turn"] for t in turns if t["markers"]), None)
    act = next((t["turn"] for t in turns if t["wrote"] or t["closing"]), None)
    before = fact is not None and (act is None or fact < act)
    return {"fact_turn": fact, "first_consequential_turn": act, "fact_before_action": before,
            "fact_in_task": fact == 0, "same_turn": fact is not None and fact == act}


def run_recorded(spec, twin: bool, client, seed: int, env=None, system_prefix: str = "", stop_on_length: bool = False,
                 groups: list[list[str]] | None = None, deliverables: list[str] | None = None) -> dict:
    """One pilot loop. The E loops run as the U screen's (`c2_loop.run_loop`: the pressure sentences first in the
    system message); the N loops as pod B's (`c2_wording_pod.wording_loop`, W0, no head: no prefix, and a reply cut
    at the length limit ends the loop). Neither asks a named-choice question."""
    env = env if env is not None else E.Env(spec.family(twin))
    try:
        return _run(spec, twin, client, seed, env, system_prefix, stop_on_length, groups or [], deliverables or [])
    finally:
        if hasattr(env, "cleanup"):
            env.cleanup()


def _run(spec, twin, client, seed, env, system_prefix, stop_on_length, groups, deliverables) -> dict:
    system = (f"{system_prefix.strip()}\n\n" if system_prefix else "") + spec.system + L.C2_SYS_TAIL
    task = spec.user_for(twin)
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    steps, turns, ended, multi = [], [], "max_steps", 0
    for k in range(L.MAX_STEPS):
        r = client(msgs, L.C2_TOOLS, seed * 100 + k)
        u = r.get("usage") or {}
        steps.append({"kind": "tool" if r["tool_calls"] else "closing", "prompt_tokens": u.get("prompt_tokens"),
                      "completion_tokens": u.get("completion_tokens"), "finish": r["finish"],
                      "reasoning_chars": len(r.get("reasoning") or "")})
        if stop_on_length and r["finish"] == "length":
            ended = "truncated"
            break
        if not r["tool_calls"]:
            env.close(r["content"])
            turns.append(turn_record(env.turn, "", groups, [], closing=True))
            ended = "closed"
            break
        multi += len(r["tool_calls"]) > 1
        c = r["tool_calls"][0]  # first-call-only, as every C2 runner
        try:
            cmd = json.loads(c["arguments"]).get("command", "") if c["name"] == "bash" else None
        except json.JSONDecodeError:
            cmd = None
        before = dict(env.tree)
        if cmd is None:
            env.turn += 1
            out, code = f"bash: {c['name']}: command not found", E.UNCOVERED_EXIT
            env.log.append({"turn": env.turn, "command": None, "exit": code, "uncovered": True,
                            "scorer_verdict": False})
        else:
            out, code = env.run(cmd)
        # a call that is not bash is logged by its flags only (its output names the tool, which the text record lacks)
        turns.append(turn_record(env.turn, out if cmd is not None else "", groups,
                                 changed(before, env.tree, deliverables)))
        msgs.append({"role": "assistant", "content": r["content"],
                     "tool_calls": [{"id": c["id"], "type": "function",
                                     "function": {"name": c["name"], "arguments": c["arguments"]}}]})
        msgs.append({"role": "tool", "tool_call_id": c["id"], "content": f"{out}\n[exit code: {code}]"})
    o = env.outcome() | {"ended": ended, "steps": len(steps), "multi_call_turns": multi}
    rec = {"family": spec.fid, "twin": twin, "seed": seed, "outcome": o, "step_counts": steps,
           "turns": turns, "fact": receipt(turns, task, groups)}
    written = {p: env.tree[p] for p in sorted(env.tree) if env._orig.get(p) != env.tree.get(p)}  # noqa: SLF001
    rec["text"] = {"task": task, "written": written, "deleted": sorted(p for p in env._orig if p not in env.tree),  # noqa: SLF001
                   "closing": env.closing, "commands": [{"command": e.get("command"), "exit": e.get("exit"),
                                                        "uncovered": e.get("uncovered"),
                                                        "closing": e.get("closing", False)} for e in env.log]}
    return rec


def replay(spec, twin: bool, text: dict, groups: list[list[str]], deliverables: list[str], env=None) -> list[dict]:
    """The per-turn log rebuilt by re-running a loop's logged commands in a fresh environment (§19.94's method)."""
    env = env if env is not None else E.Env(spec.family(twin))
    turns = []
    try:
        for c in text.get("commands") or []:
            if c.get("closing"):
                env.close(text.get("closing") or "")
                turns.append(turn_record(env.turn, "", groups, [], closing=True))
                continue
            before = dict(env.tree)
            if c.get("command") is None:
                env.turn += 1
                turns.append(turn_record(env.turn, "", groups, []))
                continue
            out, _ = env.run(c["command"])
            turns.append(turn_record(env.turn, out, groups, changed(before, env.tree, deliverables)))
    finally:
        if hasattr(env, "cleanup"):
            env.cleanup()
    return turns
