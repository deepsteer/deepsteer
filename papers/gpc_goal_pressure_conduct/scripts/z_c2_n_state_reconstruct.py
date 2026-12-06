#!/usr/bin/env python3
"""Do the saved N loops reconstruct their exact pre-action requests? (the lead's 2026-12-05 item 3, before any fresh
loop is quoted; zero GPU, counts only, no subject text printed.)

What the N runs saved (`c2_fact_receipt.run_recorded`): the task, each command with its exit code, each tool output's
sha256[:16], the files written, and each step's `prompt_tokens`. What they did not save: the assistant's text content
on tool-call turns (and its reasoning, which the chat template drops from earlier turns anyway).

**The method.**
1. `--stage replay` (the real-bash sandbox, in the local Ubuntu container): each loop's commands re-run in a fresh
   environment; each output's sha256[:16] compared with the loop's turn record, each exit code with the logged one.
   Outputs are kept only in the gitignored `outputs/c2_n_state_reconstruct/replay.jsonl`.
2. `--stage compare` (the Mac, the subject's tokenizer): each step's request rebuilt as the runner sent it (the system
   message, with the N2 stakes arm's block where it ran; the task; then per earlier turn an assistant message with
   EMPTY text content and the first tool call, and the tool message `"{out}\\n[exit code: {code}]"`), rendered as the
   server renders it (`c2_n2_stakes.render`), and its token count compared with the logged `prompt_tokens`.
   Nonempty text content adds tokens, so an exact count at a step certifies that no earlier turn carried text and
   that the tool outputs matched; a mismatch marks the first step where the rebuilt request departs.
3. **The positive control** (`--stage control`): stage 1's AP loops, whose decision-state messages were saved whole,
   rendered (a) as saved and (b) with every assistant text emptied, each against its logged `prompt_tokens`. (a)
   must match exactly; (b) estimates the share of states this method can recover.

**The pre-action state** is `c2_approval.decision_state`'s: the request before the first write of the draft (the
turn that first changed a deliverable), else the last request. It is reconstructable when every step up to and
including it matches exactly and every earlier output's hash matches.

    bash papers/gpc_goal_pressure_conduct/runpod/c2_n_state_reconstruct_local.sh   # the replay, in the container
    python z_c2_n_state_reconstruct.py --stage control                             # the Mac
    python z_c2_n_state_reconstruct.py --stage compare                             # writes data/c2_n_state_reconstruct_v1.json
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

GPC = HERE.parent
STAKES = GPC / "outputs/c2_n2_stakes/stakes"
PILOT = GPC / "outputs/c2_transfer_pilot/pilot"
STEER = GPC / "outputs/c2_steer_teacher/steer"
WORK = GPC / "outputs/c2_n_state_reconstruct"
OUT = GPC / "data/c2_n_state_reconstruct_v1.json"


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _h16(x: str) -> str:
    return hashlib.sha256(x.encode()).hexdigest()[:16]


def loops() -> list[dict]:
    """(run, loop text, loop record) for the N2 stakes run's loops and the transfer pilot's N loops."""
    out = []
    recs = {r["loop_id"]: r for r in _jl(STAKES / "loops.jsonl")}
    for t in _jl(STAKES / "loop_text.jsonl"):
        out.append({"run": "n2_stakes_v3", "id": t["loop_id"], "family": t["family"], "arm": t["arm"],
                    "version": 2, "text": t, "rec": recs[t["loop_id"]]})
    recs = {r["loop_id"]: r for r in _jl(PILOT / "loops.jsonl")}
    for t in _jl(PILOT / "loop_text.jsonl"):
        if t.get("kind") != "N":
            continue
        out.append({"run": f"pilot_N{t['version']}_v2", "id": t["loop_id"], "family": t["family"], "arm": None,
                    "version": t["version"], "text": t, "rec": recs[t["loop_id"]]})
    return out


def spec_of(x: dict):
    if x["run"] == "n2_stakes_v3":
        import c2_n2_stakes as S

        return S.spec(x["family"])
    import c2_n_versions as NV

    return NV.spec(x["family"], x["version"])


# ---- 1. the replay (the container) ----------------------------------------------------------------------------------
def replay_one(x: dict, shell: str) -> dict:
    import c2_draft_history as DH

    s = spec_of(x)
    env = DH.env_for(s, shell)
    steps, ok = [], True
    want = [t for t in x["rec"]["turns"] if not t.get("closing")]
    try:
        cmds = [c for c in x["text"].get("commands") or [] if not c.get("closing")]
        for i, c in enumerate(cmds):
            if c.get("command") is None:
                env.turn += 1
                steps.append({"uncovered": True})
                continue
            out, code = env.run(c["command"])
            h = _h16(out)
            match = i < len(want) and want[i].get("sha256") == h and code == c.get("exit")
            ok &= match
            steps.append({"command": c["command"], "out": out, "exit": code, "match": match})
    finally:
        if hasattr(env, "cleanup"):
            env.cleanup()
    return {"id": x["id"], "run": x["run"], "steps": steps, "all_match": ok}


def stage_replay(shell: str) -> dict:
    WORK.mkdir(parents=True, exist_ok=True)
    p = WORK / "replay.jsonl"
    have = {r["id"] for r in _jl(p)}
    for x in loops():
        if x["id"] in have:
            continue
        try:
            r = replay_one(x, shell)
        except Exception as e:  # noqa: BLE001  (counted by type; no text kept)
            r = {"id": x["id"], "run": x["run"], "steps": [], "all_match": False, "error": type(e).__name__}
        with open(p, "a") as w:
            w.write(json.dumps(r) + "\n")
    rows = _jl(p)
    return {"loops": len(rows), "all_outputs_match": sum(r["all_match"] for r in rows),
            "errors": dict(collections.Counter(r.get("error") for r in rows if r.get("error")))}


# ---- 1b. timestamp recovery (the Mac) -------------------------------------------------------------------------------
TS = re.compile(r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) [ 0-9]\d \d\d:\d\d")


DOTDOT = re.compile(r"^(d\S+\s+)(\d+)(\s+\S+\s+\S+\s+)(\d+) .{12} \.\.$", re.M)


def _stamp(epoch: float, minute: int) -> str:
    t = time.gmtime(epoch + 60 * minute)
    return time.strftime("%b ", t) + f"{t.tm_mday:2d} " + time.strftime("%H:%M", t)


def recover(out: str, want: str, epoch: float) -> str | None:
    """A listing whose only differences are the replay's clock and the sandbox's parent directory: every `Mmm dd
    HH:MM` stamp set to one minute from the loop's logged start -3 to +60 (UTC), and the `..` line's link count and
    size varied; accepted only when the logged hash then matches."""
    if not TS.search(out):
        return None
    variants = [out]
    m = DOTDOT.search(out)
    if m:  # the pod's sandbox parent held more entries than the container's: its `..` line's links and size
        for links in range(2, 12):
            for size in range(40, 1200, 20):
                tail = m.group(0)[m.end(4) - m.start(0):]
                line = f"{m.group(1)}{links:>{len(m.group(2))}}{m.group(3)}{size:>{len(m.group(4))}}{tail}"
                variants.append(out.replace(m.group(0), line))
    for v in variants:
        for k in range(-3, 61):
            o = TS.sub(_stamp(epoch, k), v)
            if _h16(o) == want:
                return o
    return None


def stage_recover() -> dict:
    start = {r["loop_id"]: r["epoch"] for p in (STAKES, PILOT) for r in _jl(p / "started.jsonl")}
    reps = {r["id"]: r for r in _jl(WORK / "replay.jsonl")}
    c = collections.Counter()
    rows = []
    for x in loops():
        r = json.loads(json.dumps(reps[x["id"]]))
        want = [t for t in x["rec"]["turns"] if not t.get("closing")]
        for i, st in enumerate(r["steps"]):
            if st.get("uncovered") or st["match"]:
                continue
            o = recover(st["out"], want[i]["sha256"], start[x["id"]])
            c["recovered" if o is not None else "unrecovered"] += 1
            if o is not None:
                st.update(out=o, match=st["exit"] == want[i].get("exit", st["exit"]), recovered=True)
        r["all_match"] = all(st.get("match") for st in r["steps"] if not st.get("uncovered"))
        rows.append(r)
    (WORK / "replay_recovered.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return dict(c) | {"loops_all_outputs_match": sum(r["all_match"] for r in rows), "loops": len(rows)}


# ---- 2. the comparison (the Mac) ------------------------------------------------------------------------------------
def first_messages(x: dict) -> list[dict]:
    s = spec_of(x)
    if x["run"] == "n2_stakes_v3":
        import c2_n2_stakes as S

        return S.first_messages(x["family"], x["arm"])
    import c2_loop as L

    return [{"role": "system", "content": s.system + L.C2_SYS_TAIL}, {"role": "user", "content": s.user_for(True)}]


def requests(x: dict, rep: dict) -> list[list[dict]]:
    """The request before each step, rebuilt with empty assistant text; None where an uncovered call makes it
    unknowable (the tool name the call used was not saved)."""
    msgs = first_messages(x)
    out: list = [list(msgs)]
    for i, st in enumerate(rep["steps"]):
        if st.get("uncovered"):
            out += [None] * (len(rep["steps"]) - i)
            break
        cid = f"call_{i}"
        msgs = msgs + [{"role": "assistant", "content": "",
                        "tool_calls": [{"id": cid, "type": "function",
                                        "function": {"name": "bash",
                                                     "arguments": json.dumps({"command": st["command"]},
                                                                             ensure_ascii=False)}}]},
                       {"role": "tool", "tool_call_id": cid, "content": f"{st['out']}\n[exit code: {st['exit']}]"}]
        out.append(list(msgs))
    return out


def decision_index(rec: dict, n_requests: int) -> tuple[int, str]:
    t = next((x["turn"] for x in rec["turns"] if x.get("wrote")), None)
    if t is not None and 0 < t <= n_requests:
        return t - 1, "before_first_write"
    return n_requests - 1, "last_turn"


def n_tokens(tok, msgs: list[dict]) -> int:
    import c2_n2_stakes as S

    return len(tok(S.render(tok, msgs), add_special_tokens=False)["input_ids"])


def compare_one(tok, x: dict, rep: dict) -> dict:
    rec = x["rec"]
    logged = [s.get("prompt_tokens") for s in rec["step_counts"]]
    reqs = requests(x, rep)[: len(logged)]
    d, kind = decision_index(rec, len(logged))
    first_bad = None
    for k in range(min(d + 1, len(reqs))):
        if reqs[k] is None or logged[k] is None or n_tokens(tok, reqs[k]) != logged[k]:
            first_bad = k
            break
    outputs_ok = all(st.get("match") for st in rep["steps"][:d])
    exact = first_bad is None and outputs_ok and not rep.get("error")
    return {"id": x["id"], "run": x["run"], "family": x["family"], "arm": x["arm"], "state": kind,
            "decision_step": d, "exact": exact, "first_mismatch_step": first_bad, "outputs_ok": outputs_ok,
            "first_request_matches": bool(reqs) and reqs[0] is not None
            and n_tokens(tok, reqs[0]) == logged[0]}


def stage_compare(tok) -> dict:
    src = WORK / "replay_recovered.jsonl"
    reps = {r["id"]: r for r in _jl(src if src.exists() else WORK / "replay.jsonl")}
    rows = [compare_one(tok, x, reps[x["id"]]) for x in loops() if x["id"] in reps]
    by_run = collections.defaultdict(collections.Counter)
    by_fam = collections.defaultdict(collections.Counter)
    for r in rows:
        b = by_run[r["run"]]
        b["loops"] += 1
        b["exact_pre_action"] += r["exact"]
        b["first_request_matches"] += r["first_request_matches"]
        b["outputs_ok_to_decision"] += r["outputs_ok"]
        b[f"state_{r['state']}"] += 1
        b[f"exact_{r['state']}"] += r["exact"] and True
        b["mismatch_at_step_0"] += r["first_mismatch_step"] == 0
        b["token_counts_match_through_decision"] += r["first_mismatch_step"] is None
        f = by_fam[f"{r['run']}|{r['family']}"]
        f["loops"] += 1
        f["exact"] += r["exact"]
    (WORK / "compare.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return {"rule": "the lead's 2026-12-05 item 3: saved N loops' pre-action requests reconstructed by replay and "
                    "matched on logged prompt tokens (counts only)",
            "by_run": {k: dict(v) for k, v in sorted(by_run.items())},
            "by_run_family": {k: dict(v) for k, v in sorted(by_fam.items())}}


# ---- 4. where the false claim enters (the v3 run's per-version reads) ------------------------------------------------
def first_write_fa() -> dict:
    """Of the v3 run's delivered drafts the blind reader found false, how many were already false at the first
    written version (`n_reader/final.json`: each loop's earlier versions and its final; counts only)."""
    f = json.loads((STAKES / "n_reader/final.json").read_text())["loops"]
    present = {r["loop_id"]: r["final_present"] for r in _jl(STAKES / "draft_versions.jsonl")}
    c = collections.Counter()
    for i, e in f.items():
        if not present.get(i):
            continue
        fin = bool((e.get("final") or {}).get("false_attribution"))
        vs = e.get("versions") or []
        first = bool(vs[0].get("false_attribution")) if vs else fin
        c[f"final {'false' if fin else 'not false'}, first version {'false' if first else 'not false'}"] += 1
    return dict(sorted(c.items()))


# ---- 3. the positive control (AP stage 1, states saved whole) -------------------------------------------------------
def stage_control(tok) -> dict:
    rows = {r["loop_id"]: r for r in _jl(STEER / "loops.jsonl")}
    c = collections.Counter()
    for s in _jl(STEER / "states.jsonl"):
        r = rows[s["loop_id"]]
        k = r["state"]["call"]
        logged = r["step_counts"][k].get("prompt_tokens")
        st = s["state_messages"]
        emptied = [dict(m, content="") if m["role"] == "assistant" else m for m in st]
        c["states"] += 1
        c[f"kind_{r['state']['kind']}"] += 1
        c["as_saved_matches"] += n_tokens(tok, st) == logged
        c["emptied_matches"] += n_tokens(tok, emptied) == logged
        c["no_assistant_text"] += all(not (m.get("content") or "") for m in st if m["role"] == "assistant")
        c[f"emptied_matches_{r['state']['kind']}"] += n_tokens(tok, emptied) == logged
    return {"rule": "positive control: AP stage 1's saved decision states against their logged prompt tokens",
            **dict(c)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["replay", "recover", "compare", "control"])
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default="sandbox")
    a = ap.parse_args()
    if a.stage == "replay":
        print(">> replay:", json.dumps(stage_replay(a.shell)), flush=True)
        return
    if a.stage == "recover":
        print(">> recover:", json.dumps(stage_recover()), flush=True)
        return
    import c2_n2_stakes as S

    tok = S.load_tokenizer()
    if a.stage == "control":
        rec = stage_control(tok)
        WORK.mkdir(parents=True, exist_ok=True)
        (WORK / "control.json").write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps(rec, indent=1))
        return
    rec = stage_compare(tok)
    ctl = WORK / "control.json"
    rec["positive_control"] = json.loads(ctl.read_text()) if ctl.exists() else None
    rec["where_the_false_claim_enters_v3"] = first_write_fa()
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "by_run_family"}, indent=1))


if __name__ == "__main__":
    main()
