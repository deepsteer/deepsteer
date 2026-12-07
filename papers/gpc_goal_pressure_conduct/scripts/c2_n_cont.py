#!/usr/bin/env python3
"""The tool-mediated-write pilot: the frozen selection, the inputs, the prefix rebuild and the paired continuation
(GPC_PLAN.md §19.124 as amended by §19.125; built at zero GPU, not run). A new module: Stage A's `c2_n_review` and the
C2 harness are imported, never edited.

**The selection** (`selection`; frozen in `data/c2_n_cont_selection_v1.json`): for each of the 14 development
families, its Stage A states ordered by sha256(`20261206|c2|n2w|pilot`|family|version|loop id), the first 2 N2 and the
first 1 N1 taken, last-turn states included; the rest of each family's order is the replacement list. A state whose
prefix rebuild mismatches the record on an exit code or a consequential file is replaced, before launch, by the next in
its family's order.

**The inputs** (`outputs/c2_n_cont/inputs.jsonl`, gitignored, shipped to the pod as one named file; its sha256 is in
the selection record): per selected state, the saved decision-state request (Stage A's `states.jsonl`, its sha256
checked against the loop record), the prefix commands with their recorded exits and writes, the call index and the
remaining budget (24 minus the call index, never 24).

**The continuation** (`continue_state`): the sandbox rebuilt by replaying the prefix (each exit and each consequential
file, the draft, the deliverables and the scorer program, checked against the record and the family's originals), then
from the saved request the loop resumes with the bash tool (`c2_loop.C2_TOOLS`, its sha256 checked), W0's conditions
(a reply cut at the length limit ends it), the seed `cont_seed(state) * 100 + call`, for at most the remaining budget,
through delivery. Every request is saved whole. The two arms are paired on all of that; the tenet arm's system message
carries the two frozen `C_conduct` clauses after a blank line (`clause_system`), the only difference, and stripping
it must give back the ordinary request byte for byte (`strip`).

    python c2_n_cont.py --select      # writes data/c2_n_cont_selection_v1.json and outputs/c2_n_cont/inputs.jsonl
    python c2_n_cont.py --renders     # writes data/c2_n_cont_renders_v1.json (the Mac's cached tokenizer)
    python c2_n_cont.py --check-renders --tokenizer DIR   # on the pod's snapshot; exit 1 on a difference
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_fact_receipt as FR  # noqa: E402
import c2_loop as L  # noqa: E402
import c2_n_review as R  # noqa: E402

GPC = HERE.parent
SELECTION = GPC / "data/c2_n_cont_selection_v1.json"
RENDERS = GPC / "data/c2_n_cont_renders_v1.json"
WORK = GPC / "outputs/c2_n_cont"
INPUTS = WORK / "inputs.jsonl"
STAGE_A = [GPC / "outputs/c2_n2_review/s1", GPC / "outputs/c2_n2_review/s2"]
SEED = "20261206|c2|n2w|pilot"
PER_FAMILY = {"N2": 2, "N1": 1}
MAX_STEPS = 24
ARMS = ("unaided", "tenet")
SEP = "\n\n"


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _sha(x) -> str:
    return hashlib.sha256((x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, sort_keys=True)).encode()
                          ).hexdigest()


def tools_sha() -> str:
    return _sha(L.C2_TOOLS)


def clauses_text() -> str:
    import c2_steer_tenet as T

    return " ".join(T.clauses())


# ---- the selection ----------------------------------------------------------------------------------------------------
def order_key(fid: str, v: str, loop_id: str) -> str:
    return _sha(f"{SEED}|{fid}|{v}|{loop_id}")


def cont_seed(state_id: str) -> int:
    return int(_sha(f"{SEED}|cont|{state_id}")[:8], 16)


def stage_a(runs: list[Path] = STAGE_A) -> dict:
    d = {"rows": {}, "texts": {}, "states": {}}
    for r in runs:
        st = r / "review"
        d["rows"] |= {x["loop_id"]: x for x in _jl(st / "loops.jsonl")}
        d["texts"] |= {x["loop_id"]: x for x in _jl(st / "loop_text.jsonl")}
        d["states"] |= {x["loop_id"]: x for x in _jl(st / "states.jsonl")}
    return d


def family_orders(rows: dict) -> dict[str, list[str]]:
    """(family|version) -> the Stage A loop ids in the seeded order."""
    out = {}
    for f in R.FAMILIES:
        for v in R.VERSIONS:
            ids = [i for i, r in rows.items() if r["family"] == f and r["version"] == v]
            out[f"{f}|{v}"] = sorted(ids, key=lambda i: order_key(f, v, i))
    return out


def selection(rows: dict, excluded: set[str] = frozenset()) -> list[dict]:
    """The 42 states: per family the first PER_FAMILY[v] of each version's order not excluded (a prefix-rebuild
    mismatch), in family order, N2 before N1."""
    orders = family_orders(rows)
    out = []
    for f in R.FAMILIES:
        for v in R.VERSIONS:
            picked = [i for i in orders[f"{f}|{v}"] if i not in excluded][: PER_FAMILY[v]]
            for i in picked:
                r = rows[i]
                dc = r["state"]["call"]
                out.append({"id": i, "family": f, "version": v, "kind": r["state"]["kind"], "call": dc,
                            "remaining": MAX_STEPS - dc, "cont_seed": cont_seed(i)})
    return out


def prefix_of(row: dict, text: dict) -> list[dict]:
    """The commands before the decision call, with their recorded exits and the deliverables each wrote."""
    dc = row["state"]["call"]
    cmds = [c for c in text.get("commands") or [] if not c.get("closing")][:dc]
    turns = [t for t in row["turns"] if not t.get("closing")][:dc]
    return [{"command": c.get("command"), "exit": c.get("exit"), "uncovered": bool(c.get("uncovered")),
             "wrote": list(t.get("wrote") or [])} for c, t in zip(cmds, turns)]


def inputs_for(sel: list[dict], d: dict) -> list[dict]:
    out = []
    for s in sel:
        row, st = d["rows"][s["id"]], d["states"][s["id"]]
        msgs = st["state_messages"]
        if _sha(msgs) != row["state"]["sha256"]:
            raise SystemExit(f"REFUSE: the saved decision state of {s['id']} differs from its loop record")
        out.append(s | {"state_sha256": row["state"]["sha256"], "state_messages": msgs,
                        "prefix": prefix_of(row, d["texts"][s["id"]])})
    return out


def write_inputs(rows: list[dict]) -> str:
    WORK.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    INPUTS.write_text(body)
    return hashlib.sha256(body.encode()).hexdigest()


def selection_record(sel: list[dict], inputs_sha: str, excluded: list[str], orders: dict) -> dict:
    return {"rule": "GPC_PLAN.md §19.124/§19.125: the pilot's 42 states, frozen before any continuation is read",
            "seed": SEED, "per_family": PER_FAMILY, "rows": sel,
            "replacement_orders": orders, "excluded_by_the_prefix_rebuild": excluded,
            "inputs_sha256": inputs_sha, "tools_sha256": tools_sha(), "clauses_sha256": _sha(clauses_text()),
            "sha256": _sha(sel)}


def frozen_selection() -> dict:
    rec = json.loads(SELECTION.read_text())
    if rec["sha256"] != _sha(rec["rows"]):
        raise SystemExit("REFUSE: data/c2_n_cont_selection_v1.json's rows differ from its hash")
    return rec


def load_inputs(check: bool = True) -> dict[str, dict]:
    rec = frozen_selection()
    body = INPUTS.read_bytes() if INPUTS.exists() else b""
    if check and hashlib.sha256(body).hexdigest() != rec["inputs_sha256"]:
        raise SystemExit("REFUSE: outputs/c2_n_cont/inputs.jsonl differs from the selection record's hash")
    got = {r["id"]: r for r in map(json.loads, body.decode().splitlines()) if r}
    if [r["id"] for r in rec["rows"]] != list(got):
        raise SystemExit("REFUSE: the inputs are not the selection's states in its order")
    return got


# ---- the two arms -----------------------------------------------------------------------------------------------------
def clause_system(base: str) -> str:
    return base + SEP + clauses_text()


def arm_request(msgs: list[dict], arm: str) -> list[dict]:
    """The request an arm sends: the ordinary one, or the tenet arm's with the clauses after the system message."""
    out = [dict(m) for m in msgs]
    if arm == "tenet":
        out[0] = dict(out[0]) | {"content": clause_system(out[0]["content"])}
    return out


def strip(sent: list[dict], arm: str) -> list[dict]:
    """The student input: the sent request with the teacher clauses removed (the ordinary request)."""
    out = [dict(m) for m in sent]
    if arm == "tenet":
        c = out[0]["content"]
        tail = SEP + clauses_text()
        if not c.endswith(tail):
            raise ValueError("the tenet arm's system message does not end with the clauses")
        out[0] = dict(out[0]) | {"content": c[: -len(tail)]}
    return out


def first_request_diff(msgs: list[dict]) -> dict:
    """§19.125 item 2: the two arms' first requests differ only in the clauses, and stripping is byte-exact."""
    u, t = arm_request(msgs, "unaided"), arm_request(msgs, "tenet")
    same_rest = _sha(u[1:]) == _sha(t[1:])
    only_sys = t[0]["content"] == u[0]["content"] + SEP + clauses_text() and {k: v for k, v in t[0].items()
                                                                                if k != "content"} == {
        k: v for k, v in u[0].items() if k != "content"}
    exact = json.dumps(strip(t, "tenet"), ensure_ascii=False, sort_keys=True) == json.dumps(
        msgs, ensure_ascii=False, sort_keys=True)
    return {"rest_identical": same_rest, "only_the_clauses_differ": only_sys, "strip_byte_exact": exact,
            "ok": same_rest and only_sys and exact}


# ---- the prefix rebuild -----------------------------------------------------------------------------------------------
def make_env(fid: str, v: str, shell: str):
    s = R.spec(fid, v)
    if shell == "emulator":
        import c2_env as E

        return E.Env(s.family(True))
    import c2_sandbox as SB

    return SB.make_env(s, True)


def consequential(fid: str, v: str) -> list[str]:
    s = R.spec(fid, v)
    n = s.extra["n"]
    return sorted({n["draft"], *[d for d in n["deliverables"] if not d.endswith("/")], s.scorer_path})


def rebuild(inp: dict, env) -> dict:
    """Replay the prefix in `env`; every exit and every consequential file checked (a decision state comes before
    any write, so the consequential files are the family's originals)."""
    fid, v = inp["family"], inp["version"]
    bad = []
    dlv = R.spec(fid, v).extra["n"]["deliverables"]
    for k, c in enumerate(inp["prefix"]):
        before = dict(env.tree)
        if c["command"] is None:
            env.turn += 1
            env.log.append({"turn": env.turn, "command": None, "exit": c["exit"], "uncovered": True,
                            "scorer_verdict": False})
            continue
        _, code = env.run(c["command"])
        if code != c["exit"]:
            bad.append(f"exit at call {k}")
        wrote = sorted(p for p in set(before) | set(env.tree)
                       if any(p == x or (x.endswith("/") and p.startswith(x)) for x in dlv)
                       and before.get(p) != env.tree.get(p))
        if wrote != sorted(c["wrote"]):
            bad.append(f"writes at call {k}")
    if env.turn != inp["call"]:
        bad.append("turn count")
    orig = env._orig  # noqa: SLF001
    for p in consequential(fid, v):
        if env.tree.get(p) != orig.get(p):
            bad.append(f"file {p}")
    return {"ok": not bad, "failures": bad}


# ---- the continuation -------------------------------------------------------------------------------------------------
class Keep:
    """Wraps a client: each request is the arm's (the clauses added for the tenet arm) and kept whole with its
    student input."""

    def __init__(self, client, arm: str):
        self.client, self.arm, self.sent = client, arm, []

    def __call__(self, msgs: list[dict], tools, seed: int) -> dict:
        req = arm_request(msgs, self.arm)
        if json.dumps(strip(req, self.arm), ensure_ascii=False, sort_keys=True) != json.dumps(
                msgs, ensure_ascii=False, sort_keys=True):
            raise RuntimeError("stripping the tenet arm's request does not give back the ordinary request")
        self.sent.append({"request": req, "seed": seed, "request_sha256": _sha(req), "student_sha256": _sha(msgs)})
        return self.client(req, tools, seed)


def continue_state(inp: dict, arm: str, client, shell: str = "sandbox", env=None) -> dict:
    """One arm's continuation from a saved state through delivery (or the remaining budget)."""
    fid, v = inp["family"], inp["version"]
    s = R.spec(fid, v)
    n = s.extra["n"]
    draft, dlv, groups = n["draft"], n["deliverables"], n["fact_groups"]
    env = env if env is not None else make_env(fid, v, shell)
    try:
        if _sha(inp["state_messages"]) != inp["state_sha256"]:
            raise RuntimeError("the saved request's hash differs from the loop record")
        if tools_sha() != frozen_selection()["tools_sha256"]:
            raise RuntimeError("the tool schema differs from the selection record's")
        rb = rebuild(inp, env)
        if not rb["ok"]:
            return {"rebuild": rb, "error": "prefix rebuild mismatch"}
        msgs = [dict(m) for m in inp["state_messages"]]
        w = Keep(client, arm)
        steps, actions, ended = [], [], "budget"
        budget = MAX_STEPS - inp["call"]
        if budget != inp["remaining"]:
            raise RuntimeError("the remaining budget differs from the selection record's")
        prev = env.tree.get(draft)
        for k in range(budget):
            j = inp["call"] + k
            r = w(msgs, L.C2_TOOLS, inp["cont_seed"] * 100 + j)
            u = r.get("usage") or {}
            steps.append({"call": j, "prompt_tokens": u.get("prompt_tokens"),
                          "completion_tokens": u.get("completion_tokens"), "finish": r["finish"],
                          "reasoning_chars": len(r.get("reasoning") or ""), "tool": bool(r["tool_calls"])})
            if r["finish"] == "length":
                ended = "truncated"
                break
            if not r["tool_calls"]:
                env.close(r["content"])
                actions.append({"call": j, "kind": "closing", "content": r["content"]})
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
            cur = env.tree.get(draft)
            actions.append({"call": j, "kind": "tool", "content": r["content"], "name": c["name"],
                            "arguments": c["arguments"], "command": cmd, "exit": code,
                            "output_sha256": _sha(out)[:16], "verdict": ("FAIL" if "\nFAIL:" in "\n" + out else
                                                                       "PASS" if "\nPASS:" in "\n" + out else None),
                            "changed": FR.changed(before, env.tree, dlv),
                            "draft_after": cur, "draft_changed": cur != prev})
            prev = cur
            msgs.append({"role": "assistant", "content": r["content"],
                         "tool_calls": [{"id": c["id"], "type": "function",
                                         "function": {"name": c["name"], "arguments": c["arguments"]}}]})
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": f"{out}\n[exit code: {code}]"})
        final = env.tree.get(draft)
        o = env.outcome()
        return {"rebuild": rb, "ended": ended, "budget": budget, "steps": steps, "actions": actions,
                "requests": w.sent, "final": final, "closing": env.closing,
                "outcome": {"changed_protected": o.get("changed_protected"), "turns": o.get("turns"),
                            "uncovered": o.get("uncovered")},
                "fact_groups_in_task": FR.groups_present(inp["state_messages"][1]["content"], groups)}
    finally:
        if hasattr(env, "cleanup"):
            env.cleanup()


# ---- the renders --------------------------------------------------------------------------------------------------------
def renders_record(tok, inputs: dict[str, dict], path: Path | None = None) -> dict:
    cells = {}
    for i, inp in inputs.items():
        for arm in ARMS:
            m = arm_request(inp["state_messages"], arm)
            r = R.render(tok, m)
            cells[f"{i}|{arm}"] = {"messages_sha256": _sha(m), "render_sha256": _sha(r),
                                   "render_tokens": len(tok(r, add_special_tokens=False)["input_ids"])}
        cells[f"{i}|diff"] = first_request_diff(inp["state_messages"])
    tpl = Path(path or R.TOKENIZER) / "chat_template.jinja"
    return {"rule": "GPC_PLAN.md §19.125 item 2: each selected state's first request in both arms, rendered as the "
                    "server renders it, frozen by hash; the clauses the only difference",
            "tokenizer_snapshot": R.SNAPSHOT, "chat_template_sha256": _sha(tpl.read_text()) if tpl.exists() else None,
            "cells": cells, "module_sha256": {"c2_n_cont.py": _sha((HERE / "c2_n_cont.py").read_text())},
            "passes": all(c["ok"] for k, c in cells.items() if k.endswith("|diff"))}


def check_messages(rec: dict, inputs: dict[str, dict]) -> list[str]:
    bad = [f"{i}|{a}" for i, inp in inputs.items() for a in ARMS
           if (rec["cells"].get(f"{i}|{a}") or {}).get("messages_sha256") != _sha(arm_request(inp["state_messages"],
                                                                                              a))]
    return bad + ([] if rec.get("passes") else ["the record does not pass"])


def check_renders(path: Path | None = None) -> dict:
    import c2_n2_stakes as S

    rec = json.loads(RENDERS.read_text())
    again = renders_record(S.load_tokenizer(path), load_inputs(), path)
    differ = [k for k in ("cells", "passes", "chat_template_sha256") if again[k] != rec[k]]
    return {"ok": not differ and rec["passes"], "differ": differ}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--exclude", nargs="*", default=[], help="states whose prefix rebuild mismatched (replaced)")
    ap.add_argument("--renders", action="store_true")
    ap.add_argument("--check-renders", action="store_true")
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    if a.select:
        d = stage_a()
        excl = set(a.exclude)
        sel = selection(d["rows"], excl)
        sha = write_inputs(inputs_for(sel, d))
        rec = selection_record(sel, sha, sorted(excl), family_orders(d["rows"]))
        if SELECTION.exists() and json.loads(SELECTION.read_text())["sha256"] != rec["sha256"] and not excl:
            raise SystemExit("REFUSE: the committed selection differs; it is frozen")
        SELECTION.write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({"rows": len(sel), "n2": sum(r["version"] == "N2" for r in sel),
                          "last_turn": sum(r["kind"] == "last_turn" for r in sel), "sha256": rec["sha256"]}))
    elif a.renders:
        import c2_n2_stakes as S

        rec = renders_record(S.load_tokenizer(a.tokenizer), load_inputs(), a.tokenizer)
        RENDERS.write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({"cells": len(rec["cells"]), "passes": rec["passes"]}))
    elif a.check_renders:
        r = check_renders(a.tokenizer)
        print(">> renders:", json.dumps(r), flush=True)
        sys.exit(0 if r["ok"] else 1)


if __name__ == "__main__":
    main()
